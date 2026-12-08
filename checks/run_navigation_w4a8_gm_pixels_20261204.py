"""Paired exploratory exact CPU image preprocessing cache over the verified GM BN16 Decode baseline.

The archived navigation runner supplies ownership, cleanup, natural request
timing and trajectory audits. A new service binding explicitly includes the
unaccepted cache extension; it does not pretend old fixed evidence validated
the cache. Every environment reset clears the CPU image cache via an epoch.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import traceback
from types import SimpleNamespace

import run_navigation_w4a8_opt_navigation_20261130 as old
import run_navigation_w4a8_decode_fixed_20261204 as decode_fixed
from run_navigation_w4a8_decode_navigation_20261204 import coverage as decode_coverage
from navigation_stage2_common import ROOT, read, digest
from run_navigation_w4a8_vision_baseline_20261204 import save, stop, LOCKS, BASE, ORIGINAL


def scoped_save(path, value):
    value=copy.deepcopy(value)
    if Path(path).name=='case_manifest.json':
        value['scope']='20261204 exact CPU image preprocessing cache plus exact-recipe GM BN16 Decode over frozen expanded W4A8, same paired roster'
    if Path(path).name=='result.json' and isinstance(value,dict):
        value['quality_scope']='Exploratory paired cache cohort; CPU tensor byte equality gate does not by itself establish navigation trajectory equality'
    save(path,value)


def cache_audit(directory,result):
    service=directory/'service'
    launch=read(service/'launch.json');contract=launch['cpu_pixel_cache_contract']
    assert contract['audit_mode']=='warmups' and contract['performance_claim_allowed']
    install=read(service/'cpu_pixel_cache_install.json')
    assert install['formal_vision_batch_unchanged'] and install['cache_capacity_slots']==200
    warmups=[read(service/f'cpu_pixel_audit_{i:04d}.json') for i in (0,1)]
    for i,w in enumerate(warmups):
        assert w['passed'] and w['verify'] and w['scope']=='excluded_natural_input'
        assert len(w['images'])==(2 if i==0 else 9)
        assert all(x['actual_tensor_sha_performed'] and x['native_recomputed'] and x['bitwise_passed'] for x in w['images'])
    cache_rows={r['index']:r for r in map(json.loads,(service/'cpu_pixel_cache.jsonl').read_text().splitlines())}
    receipts=[]
    for i in range(4,result['timing_end_exclusive']):
        path=service/f'cpu_pixel_audit_{i:04d}.json';value=read(path)
        assert value['index']==i and value['passed'] and not value['verify']
        assert value['scope']=='formal_no_tensor_scan'
        assert all(not x['actual_tensor_sha_performed'] and not x['native_recomputed'] and x['immutable_source'] for x in value['images'])
        cr=cache_rows[i]
        assert cr['epoch']==value['epoch']==value['cache_after']['epoch']
        assert cr['hits']==sum(x['hit'] for x in value['images'])
        assert cr['hits']+cr['misses']==len(value['images'])
        receipts.append(dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),receipt=value,cache_stats=cr))
    offset=0;epochs=[];case_resets=[]
    for case in result['episodes']:
        rows=receipts[offset:offset+case['actual_model_calls']]
        assert len(rows)==case['actual_model_calls'] and rows
        epoch=rows[0]['receipt']['epoch'];first=rows[0]['receipt']
        assert all(x['receipt']['epoch']==epoch for x in rows) and epoch not in epochs
        assert first['cache_before']['epoch']!=epoch
        assert not first['images'][0]['hit']
        assert first['cache_after']['entries']<=len(first['images'])
        epochs.append(epoch);offset+=len(rows)
        case_resets.append(dict(episode_id=case['episode_id'],epoch=epoch,first_request_index=first['index'],first_image_miss=True))
    assert offset==len(receipts)
    return dict(strict_native_cpu_tensor_gate_passed=True,full_native_vision_batch_unchanged=True,
        formal_tensor_scan_or_native_recompute=False,contract=contract,
        warmup_sources=[dict(source=(service/f'cpu_pixel_audit_{i:04d}.json').relative_to(ROOT).as_posix(),sha256=digest(service/f'cpu_pixel_audit_{i:04d}.json')) for i in (0,1)],
        total_image_slots=sum(r['cache_stats']['hits']+r['cache_stats']['misses'] for r in receipts),
        hit_image_slots=sum(r['cache_stats']['hits'] for r in receipts),
        case_cache_reset_receipts=case_resets,formal_request_receipts=receipts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',default='logs/navigation_w4a8_decode_20261204/navigation4_groupmajor_v1')
    parser.add_argument('--output',default='logs/navigation_w4a8_next_20261204/gm_pixels4_v1')
    parser.add_argument('--groups',nargs='+',choices=['awq','gptq'],default=['awq','gptq'])
    parser.add_argument('--fixed-awq',default='logs/navigation_w4a8_decode_20261204/gm_fixed_awq_reverse_v1')
    parser.add_argument('--fixed-gptq',default='logs/navigation_w4a8_decode_20261204/gm_fixed_gptq_v1')
    parser.add_argument('--base-port',type=int,default=25450)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    import serve_navigation_w4a8_gm_cpu_pixels_20261204 as service_module
    baseline=old.project_path(args.baseline); run=old.project_path(args.output)
    assert run.is_relative_to(ROOT/'logs/navigation_w4a8_next_20261204') and not run.exists()
    source=read(baseline/'result.json'); assert source['status']=='complete'
    manifest=old.navigation.verify_manifest(baseline/'manifest.json')
    original=read(ORIGINAL/'protocol.json')
    sources={name:digest(ROOT/'checks'/name) for name in service_module.SOURCE_NAMES}
    sessions=[]; bindings=[]; controls=[]
    for algorithm in args.groups:
        control=next(r for r in source['sessions'] if r['session']['algorithm']==algorithm)
        previous=next(s for s in original['sessions'] if s['algorithm']==algorithm and s['arm']=='candidate')
        session=copy.deepcopy(previous)
        session.update(label=algorithm+'_gm_pixels',service_entry='checks/serve_navigation_w4a8_gm_cpu_pixels_20261204.py',
            extra_args=['--algorithm',algorithm,'--pixel-audit','warmups','--selection',str(ROOT/session['selection'])])
        study=old.project_path(getattr(args,'fixed_'+algorithm))
        study_result=read(study/'result.json')
        assert study_result['status']=='complete' and study_result['fullmodel_output_gate']=='passed'
        pure=next(r for r in study_result['sessions'] if r['session']['decode_mode']=='groupmajor_dp4a_bn16')
        assert all(c['n']>=10 for c in pure['cells'].values())
        assert pure['model_weights_sha256']==control['model_weights_sha256']
        for name,sha in pure['service_sources_sha256'].items():
            assert digest(ROOT/'checks'/name)==sha,'Decode source changed since fixed gate: '+name
        binding=copy.deepcopy(control['fixed_evidence_binding'])
        binding.update(requested_engine=pure['engine'],effective_engine=pure['effective_execution']['effective_engine_config'],
            actual_input_tensors=study_result['actual_input_tensors'],decode_fixed_result_source=(study/'result.json').relative_to(ROOT).as_posix(),
            decode_fixed_result_sha256=digest(study/'result.json'))
        binding.update(source_sha256=sources,baseline_result_source=(baseline/control['directory']/'result.json').relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(baseline/control['directory']/'result.json'),
            new_extension_semantics='Pure GM BN16 Decode four-cell token-output gate passed; exact CPU image preprocessing cache requires exact native CPU tensor gates and paired trajectories; original complete visual batch stays unchanged.')
        sessions.append(session); bindings.append(binding); controls.append(control)
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,case_count=len(manifest['episodes']),sessions=sessions,source_sha256=sources),ensure_ascii=False))
        return
    locks=[]; completed=[]; comparisons=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+'); locks.append(h); fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute is active: '+compute
        assert shutil.disk_usage(ROOT).free>=10*1024**3
        run.mkdir(parents=True)
        frozen={'checks/'+name:sha for name,sha in sources.items()}
        for p in (Path(__file__).resolve(),ROOT/'checks/run_navigation_vision_evaluator_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_decode_fixed_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_decode_navigation_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_vision_baseline_20261204.py'):
            frozen[p.relative_to(ROOT).as_posix()]=digest(p)
        for name,sha in original['source_sha256'].items():
            assert digest(ROOT/name)==sha,'Backbone changed: '+name
            frozen[name]=sha
        for name,sha in frozen.items():
            dest=run/'source_snapshot'/name; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dest); assert digest(dest)==sha
        save(run/'manifest.json',manifest)
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),lock_paths=list(LOCKS)))
        save(run/'protocol.json',dict(created_utc=old.utc(),sessions=sessions,case_count=len(manifest['episodes']),
            source_sha256=frozen,baseline_result_source=(baseline/'result.json').relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(baseline/'result.json'),bindings=bindings,
            preregistered_quality_gate='Every paired episode: initial input, raw model output, primitive actions and complete semantic trajectory exact; no request/parser/truncation errors',
            speed_gate='Descriptive incremental improvement relative to frozen GM BN16; any positive P50/P95 change is reported with same-input confirmation, not a new >10% requirement',
            cache_epoch='Written before every real environment reset, including warmups; no cross-episode reuse',
            numerical_semantics='Exact CPU preprocessor tensor reuse, byte-verified against the native processor in excluded two natural input warmups; complete native FP16 vision, quantization and navigation policy remain unchanged'))
        original_popen=subprocess.Popen
        def popen(command,**kwargs):
            output=None
            if 'checks/run_navigation_precision_diagnostic.py' in command:
                command=list(command)
                i=command.index('checks/run_navigation_precision_diagnostic.py')
                command[i]='checks/run_navigation_vision_evaluator_20261204.py'
                output=Path(command[command.index('--output')+1])
                command+=['--cache-service-dir',str(output.parent/'service')]
            child=original_popen(command,**kwargs)
            if output is not None:
                save(output.parent/'evaluator_effective_command.json',dict(argv=command,pid=child.pid,
                    wrapper_only_change='Write epoch at each real env.reset; original evaluator.main and author policy unchanged'))
            return child
        old.subprocess=SimpleNamespace(Popen=popen,STDOUT=subprocess.STDOUT)
        old.save=scoped_save
        old.matched.checked_read=decode_fixed.checked_read
        old.candidate_coverage=decode_coverage
        original_inspect_answer=old.inspect_answer
        signal.signal(signal.SIGTERM,stop)
        for number,(session,binding,control) in enumerate(zip(sessions,bindings,controls)):
            save(run/'status.json',dict(status='running',current=session['algorithm'],completed=len(completed),updated_utc=old.utc()))
            expected_smokes=read(baseline/control['directory']/'input_warmups.json')
            smoke_position=[0]
            def inspect_paired_smoke(answer):
                gate=original_inspect_answer(answer)
                expected=expected_smokes[smoke_position[0]]['response']
                same=answer['choices'][0]['message']['content']==expected['choices'][0]['message']['content'] and answer['usage']==expected['usage']
                gate['paired_fresh_baseline_output_and_usage_equal']=same
                gate['passed']=gate['passed'] and same
                smoke_position[0]+=1
                return gate
            old.inspect_answer=inspect_paired_smoke
            result=old.run_session(run,number,session,manifest,binding,args)
            directory=run/result['directory']
            result['cache_audit']=cache_audit(directory,result)
            result['decode_install']=read(directory/'service/w4a8_decode_install.json')
            result['decode_repack']=read(directory/'service/w4a8_decode_repack.json')
            comparison=old.navigation.compare_trajectories(control['trajectory_evidence'],result['trajectory_evidence'])
            smoke_equal=[]
            for sample in (0,1):
                a=read(baseline/control['directory']/'input_warmups.json')[sample]['response']
                b=read(directory/'input_warmups.json')[sample]['response']
                smoke_equal.append(a['choices'][0]['message']['content']==b['choices'][0]['message']['content'] and a['usage']==b['usage'])
            quality=all(comparison[k] for k in ('all_initial_inputs_equal','all_actions_equal','all_model_outputs_equal','all_semantic_trajectories_equal')) and result['passed_stability'] and all(smoke_equal)
            comparison.update(algorithm=session['algorithm'],paired_quality_gate_passed=quality,natural_smoke_outputs_equal=smoke_equal,
                baseline_http_p50_s=control['request_median_s'],candidate_http_p50_s=result['request_median_s'],
                baseline_http_p95_s=control['request_p95_s'],candidate_http_p95_s=result['request_p95_s'],
                p50_reduction_percent=100*(1-result['request_median_s']/control['request_median_s']),
                p95_reduction_percent=100*(1-result['request_p95_s']/control['request_p95_s']))
            comparison['incremental_p50_and_p95_improvement_observed']=comparison['p50_reduction_percent']>0 and comparison['p95_reduction_percent']>0
            comparison['incremental_p50_improvement_observed']=comparison['p50_reduction_percent']>0
            result['paired_comparison']=comparison
            save(directory/'result.json',result); completed.append(result); comparisons.append(comparison)
            save(run/'completed.json',completed)
            for name,sha in frozen.items(): assert digest(ROOT/name)==sha,'Source changed during run: '+name
        save(run/'result.json',dict(status='complete',completed_utc=old.utc(),sessions=completed,comparisons=comparisons,
            all_quality_gates_passed=all(c['paired_quality_gate_passed'] for c in comparisons),
            all_incremental_p50_improved=all(c['incremental_p50_improvement_observed'] for c in comparisons)))
        save(run/'status.json',dict(status='complete',completed=len(completed),updated_utc=old.utc()))
        print(json.dumps(dict(status='complete',comparisons=comparisons),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(completed),updated_utc=old.utc()))
        raise
    finally:
        for h in reversed(locks): fcntl.flock(h,fcntl.LOCK_UN); h.close()


if __name__=='__main__': main()
