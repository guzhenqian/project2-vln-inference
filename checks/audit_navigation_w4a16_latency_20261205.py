"""Recheck the two original W4A16 historical hundred-case baselines on CPU."""
import hashlib
import json
from pathlib import Path

from audit_navigation_reuse_20261201 import EXPECTED_ENGINE, POLICY_KEYS, pairs
from navigation_stage2_common import ROOT, read, write

REPORT = ROOT/'reports/navigation_precision_newsystem_same100_20261201.json'
REGISTER = ROOT/'data/baseline/navigation_repair_20261112/original100.json'
OUT = ROOT/'reports/navigation_w4a16_latency_baseline_audit_20261205.json'
NATIVE = ROOT/'logs/navigation_latency_20261120/navigation_native2_v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def reference(algorithm):
    return next(NATIVE.glob(f'*_{algorithm}_w4a16_inprocess2'))


def audit():
    report = read(REPORT)
    original = read(REGISTER)
    roster = pairs(original)
    assert report['status'] == 'complete' and sha(REGISTER) == report['roster_sha256']
    assert report['roster'] == list(roster) and len(roster) == 100
    groups = {}
    for algorithm in ('awq', 'gptq'):
        name = algorithm+'_w4a16'
        group = report['groups'][name]
        assert group['provenance_counts'] == {'reused_combo100':100}
        assert {c['episode_id']: c['trajectory_id'] for c in group['cases']} == roster
        assert len(group['batches']) == 10
        directory = reference(algorithm)
        native = directory/'service'
        control_engine = read(native/'effective_inprocess_engine.json')['effective_engine_config']
        table = read(native/'repair_execution_audit.json')['frozen_launch_table']
        assert table['model_weights_sha256'] == group['model_weights_sha256']
        checked = {}
        def check(path, expected):
            if path not in checked:
                checked[path] = sha(ROOT/path)
            assert checked[path] == expected, path
        for batch in group['batches']:
            check(batch['source'], batch['source_sha256'])
            check(batch['memory_window']['source'],batch['memory_window']['sha256'])
            for path, expected in batch['supporting_sources_sha256'].items():
                check(path, expected)
            historical = Path(next(p for p in batch['supporting_sources_sha256'] if p.endswith('/launch.json'))).parent
            ctl = read(ROOT/historical/'repair_execution_audit.json')['frozen_launch_table']
            assert {k:v for k,v in table.items() if k!='prepare_seconds'} == {k:v for k,v in ctl.items() if k!='prepare_seconds'}
            launch = read(ROOT/historical/'launch.json')
            assert launch['token']=='none' and launch['keep_ratio']==1.0 and launch['recipe']==group['recipe']
            assert launch['model_weights_sha256']==read(native/'launch.json')['model_weights_sha256']
            assert launch['model_config_sha256']==read(native/'launch.json')['model_config_sha256']
            for source, expected in launch['sources_sha256'].items():
                check('checks/'+source, expected)
            engine = batch['effective_engine']
            assert all(engine[k]==v for k,v in EXPECTED_ENGINE.items())
            assert all(engine[k]==v for k,v in control_engine.items() if k!='custom_module_map')
            assert Path(engine['custom_module_map']).name=='navigation_combo_module_map_20261126.py'
            manifest = read(ROOT/batch['manifest_source'])
            assert all(original[key]==manifest[key] for key in POLICY_KEYS)
        requests = {}
        for c in group['cases']:
            check(c['steps_source'], c['steps_sha256'])
            with (ROOT/c['steps_source']).open(encoding='utf8') as stream:
                for row in map(json.loads,stream):
                    if row['model_called']:
                        assert not row['error']
                        requests[(c['episode_id'], row['step'])]=row['model_request_s']
        for row in group['request_rows']:
            check(row['timing_source'],row['timing_sha256'])
            assert requests.pop((row['episode_id'],row['step']))==row['http_s']
        assert not requests
        groups[algorithm]=dict(baseline_group=name, cases=100, requests=group['actual_model_calls'],
            native_reference=rel(directory), sources_verified=len(checked), success_count=group['success_count'],
            spl=group['spl'], p50_s=group['http_s']['p50'], p95_s=group['http_s']['p95'],
            peak_mib=group['sampled_whole_card_peak_mib'], model_weights_sha256=group['model_weights_sha256'],
            frozen_table_sha256=table['frozen_table_source']['sha256'],
            source_windows=[{'source':b['source'],'sha256':b['source_sha256']} for b in group['batches']])
    return dict(status='passed', source=rel(REPORT), source_sha256=sha(REPORT), registered_roster=rel(REGISTER),
        roster_sha256=sha(REGISTER), groups=groups,
        architecture='Historical none-token wrapper; effective engine matches native baseline except custom module map. Same frozen quantization table including shapes, same model and observed configuration.',
        scope='Original successful and unsuccessful closed-loop episodes, all real HTTP requests, same author policy. Ten full 10-case evaluator windows per method; compare cross-date timing with same-day controls.')


if __name__=='__main__':
    data=audit()
    write(OUT,data,exclusive=False)
    print(json.dumps(data['groups'],ensure_ascii=False))
