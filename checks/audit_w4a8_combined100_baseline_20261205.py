"""Verify the original100 comparator and identify the four overlapping pilot cases."""
import json
from pathlib import Path

import summarize_navigation_quant_20261201 as history
from navigation_precision_quality import verify_step

ROOT = history.ROOT
HISTORY = ROOT / 'reports/navigation_w4a8_same100_20261201.json'
BASE4 = ROOT / 'logs/navigation_w4a8_vision_reuse_20261204/baseline4_v1'
PILOTS = ROOT / 'logs/navigation_w4a8_next_20261204'
OUT = ROOT / 'reports/navigation_w4a8_combined100_baseline_audit_20261205.json'
read, sha, rel = history.read, history.sha, history.rel
POLICY = history.POLICY_FIELDS + (
    'renderer', 'invalid_output_policy', 'source_annotation_sha256',
    'author_policy_revision', 'source_full_annotation_sha256', 'scene_files',
    'differences_from_author_benchmark', 'repair_protocol_sha256',
)


def provenance(path):
    return {'source': rel(path), 'sha256': sha(path)}


def verify_pilot(directory, roster, historical_cases):
    raw = read(directory / 'result.json')
    nav = directory / 'navigation'
    manifest = read(nav / 'manifest.json')
    formal = []
    for e in raw['episodes']:
        eid = str(e['episode_id'])
        assert roster[eid] == str(e['trajectory_id'])
        file = nav / f'episode_{eid}' / 'steps.jsonl'
        assert sha(file) == raw['step_files_sha256'][rel(file)]
        rows = [json.loads(line) for line in file.read_text(encoding='utf8').splitlines()]
        for row in rows:
            verify_step(row)
            if row['model_called']:
                formal.append(row['model_request_s'])
        traj = history.trajectory(rows)
        assert traj == raw['trajectory_evidence'][eid] == historical_cases[eid]['trajectory'], eid
        assert historical_cases[eid]['success'] == e['success']
        history.close(historical_cases[eid]['spl'], e['spl'])
    assert len(formal) == raw['actual_model_calls'] and raw['error_count'] == 0
    assert len(read(nav / 'warmups.json')) == 2 and raw['timing_navigation_first_actual_request'] == 4
    history.close(history.quantile(formal, .5), raw['request_median_s'])
    history.close(history.quantile(formal, .95), raw['request_p95_s'])
    gpu = nav / 'gpu_samples.csv'
    assert sha(gpu) == raw['gpu_samples_sha256'] and raw['memory_sampling_target_ms'] == 200
    history.close(max(float(line.split(',')[1]) for line in gpu.read_text().splitlines()),
                  raw['sampled_whole_card_peak_mib'])
    info = {'result': provenance(directory / 'result.json'), 'case_ids': manifest['episodes'],
            'formal_requests': len(formal), 'memory_window': provenance(gpu),
            'exact_trajectories_vs_historical_100': len(raw['episodes']),
            'elapsed_p50_s': raw['request_median_s'], 'elapsed_p95_s': raw['request_p95_s']}
    return raw, info


def audit_group(alg, report, original):
    group = report['groups'][alg + '_candidate']
    roster = dict(zip(map(str, original['episodes']), map(str, original['trajectory_ids'])))
    cases = {c['episode_id']: c for c in group['cases']}
    assert {key: c['trajectory_id'] for key, c in cases.items()} == roster
    control_dir = BASE4 / (('00_' if alg == 'awq' else '01_') + alg + '_candidate')
    pilot_dir = PILOTS / f'silu_cpu_jpeg4_{alg}_v1' / f'00_{alg}_silu_cpu_jpeg'
    control, info_before = verify_pilot(control_dir, roster, cases)
    pilot, info_after = verify_pilot(pilot_dir, roster, cases)
    assert info_before['case_ids'] == info_after['case_ids']
    assert pilot['paired_comparison']['paired_quality_gate_passed']
    assert pilot['cache_audit']['numerical_gate_passed'] and pilot['cache_audit']['strict_bitwise_feature_gate']
    assert set(str(c['episode_id']) for c in pilot['cache_audit']['case_cache_reset_receipts']) == set(info_after['case_ids'])
    pilot_service = pilot['session']['service_entry']
    assert pilot_service == 'checks/serve_navigation_w4a8_silu_cpu_jpeg_20261204.py'
    protocol_file = pilot_dir.parent / 'protocol.json'
    for path, digest in read(protocol_file)['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    control_launch = read(control_dir / 'service/launch.json')
    control_effective = read(control_dir / 'service/effective_inprocess_engine.json')['effective_engine_config']
    pilot_launch = read(pilot_dir / 'service/launch.json')
    pilot_effective = read(pilot_dir / 'service/effective_inprocess_engine.json')['effective_engine_config']
    assert {k for k in control_effective if control_effective[k] != pilot_effective[k]} == {'custom_module_map'}
    assert control_effective.keys() == pilot_effective.keys()
    assert pilot['recipe']['decode_arm'] == 'groupmajor_dp4a_bn16'
    assert pilot['recipe']['prefill_activation'] == 'fused_silu_a8'
    receipts = []
    request_keys = []
    for b in group['batches']:
        path = ROOT / b['source']
        if b['origin'] == 'new80':
            accepted = next(r for r in report['accepted_receipts'] if r['receipt']['result_relative_to_root'] == b['source'])
            assert read(ROOT / accepted['source']) == accepted['receipt']
            assert sha(ROOT / accepted['source']) == accepted['sha256'] and sha(path) == accepted['receipt']['sha256']
        batch = history.audit_batch(path, b['origin'])
        assert batch['source_sha256'] == b['source_sha256']
        assert batch['supporting_sources_sha256'] == b['supporting_sources_sha256']
        raw = read(path)
        assert raw['session'] == control['session']
        assert raw['engine'] == control['engine']
        assert raw['recipe'] == control['recipe'] and raw['recipe']['decode_arm'] == 'old_w4a8'
        assert raw['source_sha256'] == control['source_sha256'] and raw['model_weights_sha256'] == pilot['model_weights_sha256']
        assert batch['effective_engine'] == control_effective and control_effective['enable_mp_engine'] is False
        launch = read(path.parent / 'service/launch.json')
        for key in ('versions', 'model_weights_sha256', 'model_config_sha256', 'selection_sha256'):
            assert launch[key] == control_launch[key] == pilot_launch[key], key
        assert sha(ROOT / raw['session']['selection']) == launch['selection_sha256']
        for directory in (path.parent, control_dir, pilot_dir):
            manifest = read(directory / 'navigation/manifest.json')
            assert all(original[k] == manifest[k] for k in POLICY)
        assert raw['memory_scope'] == control['memory_scope'] == pilot['memory_scope']
        assert raw['memory_sampling_target_ms'] == 200
        assert batch['memory_window'] == b['memory_window'] and batch['install'] == b['install']
        assert batch['install']['additional_resident_cache_mib'] == 3465
        for c in batch['cases']:
            assert c['steps_sha256'] == cases[c['episode_id']]['steps_sha256']
            assert c['trajectory'] == cases[c['episode_id']]['trajectory']
        for req in batch['requests']:
            request_keys.append((req['episode_id'], req['step'], req['http_s'], req['timing_sha256'], req['candidate_receipt_sha256']))
        receipts.append({'result':provenance(path), 'origin':b['origin'], 'cases':batch['summary']['case_count'],
                         'requests':len(batch['requests']), 'engine':provenance(path.parent/'service/effective_inprocess_engine.json'),
                         'memory_window':batch['memory_window']})
    assert len(receipts) == 5 and sum(b['cases'] for b in receipts) == len(roster) == len(cases) == 100
    assert request_keys == [(r['episode_id'], r['step'], r['http_s'], r['timing_sha256'], r['candidate_receipt_sha256'])
                            for r in group['request_rows']]
    assert len({(r[0],r[1]) for r in request_keys}) == len(request_keys)
    times = [r[2] for r in request_keys]
    history.close(history.quantile(times,.5),group['http_s']['p50'])
    history.close(history.quantile(times,.95),group['http_s']['p95'])
    return dict(baseline_group=alg+'_candidate', historical_identity_count=len(roster),
                model_weights_sha256=control_launch['model_weights_sha256'],
                model_config_sha256=control_launch['model_config_sha256'], versions=control_launch['versions'],
                selection_sha256=control_launch['selection_sha256'], baseline_service=control['session']['service_entry'],
                winner_service=pilot_service, winner_protocol=provenance(protocol_file),
                effective_common_engine=group['effective_common_engine'], effective_mp_engine=False,
                recipe=control['recipe'], formal_requests=len(times), cases=100, success=group['success_count'],
                sr=group['sr'], spl=group['spl'], http_p50_s=group['http_s']['p50'], http_p95_s=group['http_s']['p95'],
                peak_mib=group['sampled_whole_card_peak_mib'], batches=receipts,
                pilot_before=info_before,pilot_after=info_after)


def main():
    report = read(HISTORY)
    roster_file = ROOT / report['roster_source']
    assert sha(roster_file) == report['roster_sha256']
    original = read(roster_file)
    groups = {a: audit_group(a, report, original) for a in ('awq','gptq')}
    audit = dict(status='verified', historical_summary=provenance(HISTORY), roster=provenance(roster_file),
                 groups=groups, policy_fields_verified=list(POLICY),
                 decision='Use 12/1 expanded-INT8 Prefill candidate, original Decode, as the slide-17 pre-optimization arm. Its ten original evaluator windows and two 12/4 four-case pre-optimization windows have matching runtime source hashes, model, engine, navigation policy and measurement scope.',
                 existing_winner_four='Eligible full closed-loop pilot, four of the same100; count these IDs once per weight. When running all 100 afresh use the new run exclusively. Four selection cases and the twelve holdout-replay cases remain development data.',
                 timing_window='model_called=true navigation requests only. 200 ms whole-card GPU samples over evaluator lifetime including initialization and two evaluator warmups; service startup, shape checks and flush excluded. Historical/modern windows were observed on different dates.',
                 excluded='old_w4a8, GM16-only, fixed-input replay, and twelve-history heldout replay are distinct arms or protocols.')
    temp = OUT.with_suffix('.json.tmp')
    temp.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    temp.replace(OUT)
    print(rel(OUT), [(a,g['formal_requests']) for a,g in groups.items()])


if __name__ == '__main__':
    main()
