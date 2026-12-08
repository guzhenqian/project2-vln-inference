"""CPU-only v2 audit: compare the JPEG epoch value with canonical visual epoch.

All frozen v1 numeric, copy, capacity, transfer and case-cold checks are reused
unchanged. Only a private in-memory read adapter canonicalizes JPEG epoch values.
No original files/globals are changed and this module cannot start a service.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
from types import FunctionType

from navigation_stage2_common import ROOT, read, digest
import run_navigation_w4a8_gm_gpu64_jpeg_next_20261204 as frozen
from run_w4a8_decode_same100_20261204 import save, utc, project, audit_launch

BASE = ROOT/'logs/navigation_w4a8_next_20261204'
V1_SHA = 'a4a1208879ce962e6ecc9e0b9696bcb948f2c6694952c69f52d1037e4af7ac12'


def cache_audit(directory, result):
    assert digest(Path(frozen.__file__)) == V1_SHA
    epochs = []
    def epoch_read(path):
        value = read(path)
        if Path(path).name.startswith('jpeg_preprocess_'):
            raw = value['epoch']
            assert isinstance(raw, (str, int)) and not isinstance(raw, bool)
            canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
            assert json.loads(canonical) == raw
            # Exact canonical representation used by the visual runtime. Keep
            # original raw values and file hashes as independent evidence.
            epochs.append(dict(index=value['index'], jpeg_epoch_value=raw,
                canonical_visual_epoch=canonical, source=Path(path).relative_to(ROOT).as_posix(), sha256=digest(path)))
            value = dict(value, epoch=canonical)
        return value
    isolated = FunctionType(frozen.cache_audit.__code__, dict(frozen.cache_audit.__globals__, read=epoch_read),
                            'cache_audit_v1_with_epoch_representation_adapter')
    audited = isolated(directory, result)
    assert len(epochs) == result['timing_end_exclusive']
    for item in epochs[4:]:
        visual = read(directory/'service'/f"vision_cache_request_{item['index']:04d}.json")
        assert visual['epoch'] == item['canonical_visual_epoch']
        assert json.loads(visual['epoch']) == item['jpeg_epoch_value']
    audited['audit_version'] = 'gpu64_jpeg_epoch_value_v2'
    audited['original_audit_source_sha256'] = V1_SHA
    audited['epoch_representation_evidence'] = epochs
    audited['normalization_scope'] = 'Only decode/value versus canonical JSON epoch representation; every frozen v1 assertion retained; disk receipts untouched'
    return audited


def phase_with_logits(service, begin, end):
    rows = []
    for i in range(begin, end):
        path = service/f'timing_{i:03d}.json'
        timing = read(path); steps = timing['steps']
        assert timing['index'] == i and steps[0]['phase'] == 'prefill'
        dec = steps[1:]
        assert dec and all(s['phase'] == 'decode' and s['execution_mode'] == 'replay' for s in dec)
        pre = steps[0]['timers']; logits = pre['logits']['cuda_interval_ms']
        rows.append(dict(index=i, vision_ms=pre['vision']['cuda_interval_ms'],
            language_prefill_with_logits_ms=pre['language']['cuda_interval_ms']+logits,
            model_prefill_with_logits_ms=pre['model']['cuda_interval_ms']+logits,
            decode_with_logits_total_ms=sum(s['timers']['model']['cuda_interval_ms']+s['timers']['logits']['cuda_interval_ms'] for s in dec),
            actual_decode_forwards=len(dec), source=path.relative_to(ROOT).as_posix(), sha256=digest(path)))
    count = sum(r['actual_decode_forwards'] for r in rows)
    keys = ('vision_ms', 'language_prefill_with_logits_ms', 'model_prefill_with_logits_ms', 'decode_with_logits_total_ms')
    summary = {key:dict(p50_ms=statistics.median(r[key] for r in rows),
        p95_ms=frozen.old.fixed.quantile([r[key] for r in rows], .95), mean_ms=statistics.fmean(r[key] for r in rows)) for key in keys}
    return dict(requests=rows, summary=summary, actual_decode_forwards=count,
        decode_with_logits_ms_per_actual_forward=sum(r['decode_with_logits_total_ms'] for r in rows)/count,
        scope='Prefill and Decode include their respective output Logits. Language Prefill is part of model Prefill. Decode divisor is actual forward count.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='logs/navigation_w4a8_next_20261204/gm_gpu64_jpeg4_awq_v1')
    p.add_argument('--output', default='logs/navigation_w4a8_next_20261204/gm_gpu64_jpeg4_awq_reaudited_v2')
    args = p.parse_args()
    source, output = project(args.source), project(args.output)
    assert source.is_relative_to(BASE) and output.is_relative_to(BASE) and not output.exists()
    protocol = read(source/'protocol.json'); failure = read(source/'failure.json')
    assert 'cache_audit' in failure['traceback'] and "epoch==visual_reset['epoch']" in failure['traceback']
    assert read(source/'status.json')['status'] == 'failed'
    baseline_result_path = project(protocol['baseline_result_source'])
    assert digest(baseline_result_path) == protocol['baseline_result_sha256']
    baseline = baseline_result_path.parent
    controls = read(baseline_result_path)
    assert controls['status'] == 'complete'
    manifest = read(source/'manifest.json')
    assert manifest['episodes'] == read(baseline/'manifest.json')['episodes'] and len(manifest['episodes']) == 4
    source_files = {str((source/name).relative_to(ROOT)):digest(source/name) for name in ('protocol.json', 'status.json', 'failure.json', 'manifest.json')}
    for name, sha in protocol['source_sha256'].items():
        assert digest(source/'source_snapshot'/name) == sha
        assert digest(ROOT/name) == sha
    sessions=[]; comparisons=[]
    for ordinal, planned in enumerate(protocol['sessions']):
        directory = source/f"{ordinal:02d}_{planned['label']}"
        original = read(directory/'result.json'); result = copy.deepcopy(original)
        assert original['session'] == planned and original['status'] == 'complete'
        folder, service = directory/'navigation', directory/'service'
        fresh = frozen.old.audit_navigation(folder, service, first_index=2)
        assert all(original[key] == value for key, value in fresh.items())
        assert original['gpu_samples_sha256'] == digest(folder/'gpu_samples.csv')
        assert original['candidate_execution_audit'] == frozen.decode_coverage(service, 4, fresh['timing_end_exclusive'])
        trajectories = frozen.old.navigation.trajectory_evidence(folder, manifest['episodes'])
        assert original['trajectory_evidence'] == trajectories
        launch = read(service/'launch.json')
        assert launch['sources_sha256'] == original['source_sha256']
        assert all(protocol['source_sha256']['checks/'+name] == sha for name,sha in launch['sources_sha256'].items())
        launch, effective = audit_launch(service, 'groupmajor_dp4a_bn16', dict(
            service_source_sha256=launch['sources_sha256'], model_weights_sha256=original['model_weights_sha256'],
            selection_sha256=digest(project(planned['selection']))))
        assert launch['engine'] == original['engine'] and launch['recipe'] == original['recipe']
        assert effective['effective_engine_config'] == original['fixed_evidence_binding']['effective_engine']
        result['cache_audit'] = cache_audit(directory, original)
        result['decode_install'] = read(service/'w4a8_decode_install.json')
        result['decode_repack'] = read(service/'w4a8_decode_repack.json')
        result['phase_with_logits'] = phase_with_logits(service, 4, fresh['timing_end_exclusive'])
        control = next(s for s in controls['sessions'] if s['session']['algorithm'] == planned['algorithm'])
        reference_directory = baseline/control['directory']
        reference_trajectories = frozen.old.navigation.trajectory_evidence(reference_directory/'navigation', manifest['episodes'])
        assert reference_trajectories == control['trajectory_evidence']
        comparison = frozen.old.navigation.compare_trajectories(reference_trajectories, trajectories)
        smoke_equal=[]
        for sample in (0,1):
            a=read(reference_directory/'input_warmups.json')[sample]['response']
            b=read(directory/'input_warmups.json')[sample]['response']
            smoke_equal.append(a['choices'][0]['message']['content']==b['choices'][0]['message']['content'] and a['usage']==b['usage'])
        quality=all(comparison[k] for k in ('all_initial_inputs_equal','all_actions_equal','all_model_outputs_equal','all_semantic_trajectories_equal')) and result['passed_stability'] and all(smoke_equal)
        comparison.update(algorithm=planned['algorithm'],paired_quality_gate_passed=quality,natural_smoke_outputs_equal=smoke_equal,
            baseline_http_p50_s=control['request_median_s'],candidate_http_p50_s=result['request_median_s'],
            baseline_http_p95_s=control['request_p95_s'],candidate_http_p95_s=result['request_p95_s'],
            p50_reduction_percent=100*(1-result['request_median_s']/control['request_median_s']),
            p95_reduction_percent=100*(1-result['request_p95_s']/control['request_p95_s']))
        comparison['incremental_p50_and_p95_improvement_observed']=comparison['p50_reduction_percent']>0 and comparison['p95_reduction_percent']>0
        comparison['incremental_p50_improvement_observed']=comparison['p50_reduction_percent']>0
        result['paired_comparison']=comparison
        # Relative raw directory remains resolvable from the new summary base;
        # raw results/services/navigation are not copied or rewritten.
        result['original_directory']=original['directory']
        result['directory']=Path(os.path.relpath(directory, output)).as_posix()
        result['raw_directory_source']=directory.relative_to(ROOT).as_posix()
        result['reaudited_session_summary']=f"audited_sessions/{planned['algorithm']}/result.json"
        result['recovery_scope']='No new GPU or navigation run; raw v1 is complete, its final cache audit had an epoch representation mismatch; this v2 independently audits original evidence'
        sessions.append(result);comparisons.append(comparison)
        for name in ('result.json','input_warmups.json','navigation/gpu_samples.csv','service/launch.json','service/effective_inprocess_engine.json'):
            source_files[(directory/name).relative_to(ROOT).as_posix()]=digest(directory/name)
        source_files.update(original['step_files_sha256'])
        for row in result['phase_with_logits']['requests']:
            source_files[row['source']]=row['sha256']
    assert not any(n in sys.modules for n in ('torch','lmdeploy','triton'))
    for name, sha in source_files.items(): assert digest(project(name)) == sha
    output.mkdir(parents=True)
    shutil.copyfile(source/'manifest.json', output/'manifest.json')
    save(output/'protocol.json', dict(schema='read_only_gpu64_jpeg_reaudit/v2', created_utc=utc(),
        source_run=source.relative_to(ROOT).as_posix(), source_files_sha256=source_files,
        audit_source=Path(__file__).resolve().relative_to(ROOT).as_posix(), audit_sha256=digest(__file__), original_audit_sha256=V1_SHA,
        baseline_result_source=protocol['baseline_result_source'], baseline_result_sha256=protocol['baseline_result_sha256'],
        gpu_started=False, old_failed_evidence_preserved=True, epoch_change='Compare raw JPEG value with canonical JSON visual epoch, never relax byte/trajectory gates'))
    for session in sessions: save(output/session['reaudited_session_summary'],session)
    save(output/'result.json', dict(status='complete', completed_utc=utc(), sessions=sessions, comparisons=comparisons,
        all_quality_gates_passed=all(c['paired_quality_gate_passed'] for c in comparisons),
        all_incremental_p50_improved=all(c['incremental_p50_improvement_observed'] for c in comparisons),
        gpu_started=False, source_run=source.relative_to(ROOT).as_posix(), audit_kind='CPU-only re-audit of original completed four-case raw navigation'))
    save(output/'status.json', dict(status='complete',completed=len(sessions),updated_utc=utc(),gpu_started=False))
    print(json.dumps(dict(status='complete',gpu_started=False,output=output.relative_to(ROOT).as_posix(),comparisons=comparisons),ensure_ascii=False))


if __name__=='__main__':main()
