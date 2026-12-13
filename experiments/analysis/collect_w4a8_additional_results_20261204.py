"""Build a compact, provenance-bound evidence file from specified complete experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median

from compare_w4a8_latency_pilot_20261204 import compare, quantile


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'logs/navigation_w4a8_vision_reuse_20261204/baseline4_v1'
DECODE = ROOT/'logs/navigation_w4a8_decode_20261204'


def source(path):
    data = path.read_bytes()
    return json.loads(data), {'path': path.relative_to(ROOT).as_posix(),
                              'sha256': hashlib.sha256(data).hexdigest()}


def fixed_runs(paths):
    results = []
    for path in paths:
        cohort, evidence = source(path/'result.json')
        assert cohort['status'] == 'complete' and cohort['fullmodel_output_gate'] == 'passed'
        sessions = cohort['sessions']
        cells = []
        for s in sessions:
            for cell_id, c in s['cells'].items():
                cells.append(dict(algorithm=s['session']['algorithm'], mode=s['session']['decode_mode'],
                                  sample_cell=cell_id, http_p50_s=c['metrics']['http_total_s']['p50'],
                                  http_p95_s=c['metrics']['http_total_s']['p95'],
                                  decode_including_head_ms_per_forward=c['decode_with_logits_ms_per_actual_forward']))
        results.append(dict(source=evidence, comparisons=cohort['comparisons'], cells=cells,
                            output_gate=cohort['fullmodel_output_gate']))
    return results


def paired_navigation(directories):
    results = []
    for directory in directories:
        candidate, evidence = source(directory/'result.json')
        assert candidate['case_count'] == 4 and not candidate['error_count']
        algorithm = candidate['session']['algorithm']
        baseline = next(BASE.glob('*_'+algorithm+'_candidate'))
        results.append(dict(source=evidence, algorithm=algorithm, **compare(baseline, directory)))
    return results


def real_request_replay(directories):
    output = []
    for directory in directories:
        cohort, evidence = source(directory/'result.json')
        assert cohort['status'] == 'complete'
        comparison = cohort['comparison']
        pairs = comparison['pairs']
        assert comparison['inputs_bytewise_identical'] and len({p['episode_id'] for p in pairs}) == len(pairs) == 100
        base = [p['old_http_s'] for p in pairs]
        opt = [p['groupmajor_http_s'] for p in pairs]
        assert abs((1 - median(opt) / median(base))*100 - comparison['p50_reduction_percent']) < 1.e-8
        # The case is the unit of resampling. Each pair stays together.
        rng = random.Random(1204)
        bootstrap = []
        for _ in range(4000):
            indices = rng.choices(range(len(pairs)), k=len(pairs))
            bootstrap.append(100*(1-median(opt[i] for i in indices)/median(base[i] for i in indices)))
        output.append(dict(source=evidence, algorithm=cohort['algorithm'], requests=len(pairs),
                           sessions=[{k:s[k] for k in ('mode', 'http_p50_s', 'http_p95_s', 'http_mean_s',
                                                        'phases', 'sampled_whole_card_peak_mib')} for s in cohort['sessions']],
                           comparison={k:v for k,v in comparison.items() if k!='pairs'},
                           same_ids=sum(p['output_token_ids_equal'] for p in pairs),
                           pairs_faster=sum(o < b for o,b in zip(opt,base)),
                           pairs_over_ten_percent=sum(o < .9*b for o,b in zip(opt,base)),
                           paired_case_bootstrap_p50_reduction_95_percentile_pct=[
                               quantile(bootstrap,.025),quantile(bootstrap,.975)],
                           bootstrap_scope='4000 paired resamples of the 100 case-request pairs. '
                           'Describes case mix for these measured times; excludes between-session variation.'))
    return output


def dp4a_layer_checks():
    samples = []
    for path in sorted(DECODE.glob('*dp4a*/*result.json')):
        row, evidence = source(path)
        if not row.get('projection_results') or 'dp4a' not in row['scope']:
            continue
        data = row['projection_results']
        if 'repacked_dp4a_bn16' not in data[0]['candidates']:
            continue
        assert row['status'] == 'complete' and len(data) == 4
        arms = {}
        for name in ('old_packed_mma', 'repacked_dp4a_bn16'):
            assert all(p['candidates'][name]['status'] == 'measured_exact' for p in data)
            arms[name] = {mode: 1000 * sum(p['candidates'][name]['timing'][mode]['p50_ms'] for p in data)
                          for mode in ('warm_graph', 'cold_graph')}
        samples.append(dict(algorithm=row['algorithm'], layer=data[0]['layer'], source=evidence,
                            unit='microseconds, sum of four projection medians', arms=arms))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed', type=Path, nargs='+', required=True)
    parser.add_argument('--navigation', type=Path, nargs='+', required=True)
    parser.add_argument('--replay', type=Path, nargs='*', default=[])
    parser.add_argument('--extra', type=Path, nargs='*', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    opportunity, evidence = source(ROOT/'logs/navigation_w4a8_headroom_20261204/opportunities.json')
    padded, padded_source = source(ROOT/'logs/navigation_w4a8_headroom_20261204/padded_vision_estimate.json')
    baseline, baseline_source = source(ROOT/'reports/navigation_w4a8_same100_20261201.json')
    reference = {}
    for algorithm in ('awq', 'gptq'):
        g = baseline['groups'][algorithm+'_candidate']
        reference[algorithm] = {k: g[k] for k in ('case_count', 'success_count', 'actual_model_calls', 'sr',
                                                  'spl', 'http_s', 'sampled_whole_card_peak_mib')}
    record = dict(
        scope='Additional latency relative to the accepted 100-case expanded W4A8 Prefill, same frozen AWQ/GPTQ checkpoints.',
        threshold='Strictly more than 10% lower pooled real-request median on matched navigation cases.',
        historical_reference=dict(source=baseline_source, groups=reference),
        kernel_layer_checks=dp4a_layer_checks(),
        fixed_input=fixed_runs([p.resolve() for p in args.fixed]),
        navigation=paired_navigation([p.resolve() for p in args.navigation]),
        one_real_request_per_case=real_request_replay([p.resolve() for p in args.replay]),
        offline_only=dict(source=evidence, image_assumptions=opportunity['image_assumptions'],
                          draft_assumptions=opportunity['draft_assumptions'], groups=opportunity['groups'],
                          padded_source=padded_source, padded_estimate=padded['groups']),
        extra_evidence=[source(p.resolve())[1] for p in args.extra])
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
