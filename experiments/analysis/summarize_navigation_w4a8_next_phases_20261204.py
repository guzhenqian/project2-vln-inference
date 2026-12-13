"""CPU-only reconstruction of next-stage paired navigation phases and component contracts.

Reads completed runs only. Actual HTTP requests determine the population;
Prefill/Decode each include their respective logits, and Decode is weighted by
the actual replay forward count. No model/runtime modules are imported.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def quantile(values, p):
    values = sorted(values)
    at = (len(values) - 1) * p
    lo, hi = math.floor(at), math.ceil(at)
    return values[lo] + (values[hi] - values[lo]) * (at - lo)


def stats(rows):
    n = len(rows)
    forwards = sum(r['actual_decode_forwards'] for r in rows)
    answer = dict(requests=n, actual_decode_forwards=forwards,
                  completion_tokens=sum(r['completion_tokens'] for r in rows))
    for field in ('http_s', 'vision_ms', 'language_prefill_with_logits_ms',
                  'model_prefill_with_logits_ms', 'decode_with_logits_total_ms',
                  'decode_model_total_ms', 'decode_logits_total_ms'):
        values = [r[field] for r in rows]
        answer[field] = dict(mean=statistics.fmean(values),
                             p50=quantile(values, .5), p95=quantile(values, .95))
    answer['decode_with_logits_ms_per_actual_forward'] = (
        sum(r['decode_with_logits_total_ms'] for r in rows) / forwards)
    return answer


def session_audit(run, session):
    folder = (run / session['directory']).resolve()
    assert folder.is_relative_to(ROOT / 'logs')
    source = folder / 'result.json'
    r = read(source)
    assert r['status'] == 'complete' and r['passed_stability']
    index = r['timing_start'] + 2
    assert index == 4
    requests, cases = [], []
    for case in r['episodes']:
        stepfile = folder / 'navigation' / ('episode_' + case['episode_id']) / 'steps.jsonl'
        assert digest(stepfile) == r['step_files_sha256'][rel(stepfile)]
        case_rows = []
        for step in map(json.loads, stepfile.read_text(encoding='utf-8').splitlines()):
            if not step.get('model_called'):
                continue
            assert step.get('error') is None
            path = folder / 'service' / f'timing_{index:03d}.json'
            timing = read(path)
            assert timing['index'] == index
            pre = [s for s in timing['steps'] if s['phase'] == 'prefill']
            dec = [s for s in timing['steps'] if s['phase'] == 'decode']
            assert len(pre) == 1 and len(pre) + len(dec) == len(timing['steps'])
            assert all(s['execution_mode'] == 'replay' for s in dec)
            pre = pre[0]
            timer = lambda s, key: s['timers'][key]['cuda_interval_ms']
            first_logits = timer(pre, 'logits')
            dec_model = sum(timer(s, 'model') for s in dec)
            dec_logits = sum(timer(s, 'logits') for s in dec)
            row = dict(episode_id=case['episode_id'], trajectory_id=case['trajectory_id'],
                       navigation_step=step['step'], request_index=index,
                       http_s=step['model_request_s'], image_count=step['image_count'],
                       completion_tokens=step['usage']['completion_tokens'],
                       prompt_tokens=step['usage']['prompt_tokens'],
                       actual_decode_forwards=len(dec), vision_ms=timer(pre, 'vision'),
                       language_prefill_with_logits_ms=timer(pre, 'language') + first_logits,
                       model_prefill_with_logits_ms=timer(pre, 'model') + first_logits,
                       decode_model_total_ms=dec_model, decode_logits_total_ms=dec_logits,
                       decode_with_logits_total_ms=dec_model + dec_logits,
                       timing_source=rel(path), timing_sha256=digest(path))
            receipt_path = folder / 'service' / f'w4a8_decode_execution_{index:03d}.json'
            if receipt_path.exists():
                receipt = read(receipt_path)
                assert receipt['index'] == index
                assert receipt['actual_decode_forwards'] == len(dec)
                assert receipt['candidate_prefill_module_count'] == 144
                assert receipt['new_decode_capture_module_count'] == 144
                assert receipt['compile_cache_unchanged'] and not receipt['old_decode_graph_claim']
                assert receipt['decode_fallback_calls'] == 0
                row['decode_receipt_source'] = rel(receipt_path)
                row['decode_receipt_sha256'] = digest(receipt_path)
            case_rows.append(row)
            index += 1
        assert len(case_rows) == case['actual_model_calls']
        cases.append(dict(**case, phase_metrics=stats(case_rows)))
        requests.extend(case_rows)
    assert index == r['timing_end_exclusive']
    assert len(requests) == r['actual_model_calls']
    metrics = stats(requests)
    assert math.isclose(metrics['http_s']['p50'], r['request_median_s'], abs_tol=1e-12)
    assert math.isclose(metrics['http_s']['p95'], r['request_p95_s'], abs_tol=1e-12)
    assert metrics['completion_tokens'] == r['completion_tokens']
    answer = dict(algorithm=r['session']['algorithm'], label=r['session']['label'],
                  source=rel(source), sha256=digest(source), case_count=r['case_count'],
                  success_count=r['success_count'], sr=r['sr'], spl=r['spl'],
                  http_p50_s=r['request_median_s'], http_p95_s=r['request_p95_s'],
                  sampled_whole_card_peak_mib=r['sampled_whole_card_peak_mib'],
                  timing_first_formal=4, timing_end_exclusive=index,
                  phase_metrics=metrics, cases=cases, requests=requests,
                  paired_comparison=session.get('paired_comparison', r.get('paired_comparison')),
                  cohort_result_source=rel(run/'result.json'), cohort_result_sha256=digest(run/'result.json'))
    launch = read(folder/'service'/'launch.json')
    answer['component_contracts'] = {key:value for key,value in launch.items() if key.endswith('_contract') or key in ('decode_mode','silu_mode','recipe')}
    answer['visual_scope'] = 'Full visual wrapper CUDA interval including cache/transfer/assembly and actual miss encoding' if 'vision_cache_contract' in launch else 'Original native visual encoder CUDA interval'
    evidence_paths=set()
    for pattern in ('*install*.json', '*numeric_000[01].json', '*copy_gate_0001.json'):
        evidence_paths.update((folder/'service').glob(pattern))
    answer['component_audit_sources']=[dict(source=rel(path),sha256=digest(path)) for path in sorted(evidence_paths)]
    for name in ('w4a8_decode_install.json', 'w4a8_decode_repack.json'):
        path = folder / 'service' / name
        if path.exists():
            answer[name.removesuffix('.json')] = dict(source=rel(path), sha256=digest(path), receipt=read(path))
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='append', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    output = ROOT / args.output
    assert output.is_relative_to(ROOT / 'reports') and not output.exists()
    sessions = []
    for name in args.run:
        run = ROOT / name
        cohort = read(run / 'result.json')
        assert cohort['status'] == 'complete'
        sessions.extend(session_audit(run, s) for s in cohort['sessions'])
    result = dict(status='complete', scope='Exploratory paired navigation; cohorts remain separate with exact raw request provenance; recovered metadata retains both the raw and supplementary cohort evidence',
                  timing_contract=dict(http='Real natural navigation model request roundtrip, no added idle; indices 0-3 excluded warmups',
                                       phases='CUDA intervals; cache candidates use the complete visual wrapper including routing, transfers and assembly. Language and model Prefill each add first logits; model Prefill contains vision/language and is not additive with them. Decode adds every actual replay forward and its logits.',
                                       decode_divisor='Actual model forwards, not returned completion tokens',
                                       memory='Whole-card 200 ms sampling during the original evaluator window; per-source peak retained, no averaging or cache-allocation substitution'),
                  sessions=sessions)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='complete', source=rel(output), sessions=[dict(label=s['label'], requests=s['phase_metrics']['requests'], http_p50_s=s['http_p50_s'], http_p95_s=s['http_p95_s']) for s in sessions]), ensure_ascii=False))


if __name__ == '__main__':
    main()
