"""Estimate visual work for the 9-image-only padded candidate from real request histories."""
from collections import Counter, OrderedDict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/navigation_w4a8_same100_20261201.json'
OUTPUT = ROOT / 'logs/navigation_w4a8_headroom_20261204/padded_vision_estimate.json'


def estimate(group):
    requests = {(r['episode_id'], r['step']): r for r in group['request_rows']}
    baseline = []
    estimated = []
    histogram = Counter()
    for case in group['cases']:
        raw = (ROOT / case['steps_source']).read_bytes()
        assert sha256(raw).hexdigest() == case['steps_sha256']
        cache = OrderedDict()
        for line in raw.splitlines():
            step = json.loads(line)
            if not step['model_called']:
                continue
            ids = step['request_image_sha256']
            row = requests[case['episode_id'], step['step']]
            baseline_ms = row['http_s'] * 1000
            baseline.append(baseline_ms)
            if len(ids) != 9:
                histogram['native_other_shape'] += 1
                estimated.append(baseline_ms)
                continue
            missing = len(set(ids).difference(cache))
            encoded = next(n for n in (0, 3, 6, 8, 9) if n >= missing)
            histogram[f'padded_{encoded}'] += 1
            estimated.append(baseline_ms - row['vision_ms'] * (9 - encoded) / 9)
            for entry in ids:
                cache[entry] = None
                cache.move_to_end(entry)
            while len(cache) > 200:
                cache.popitem(last=False)
    assert len(baseline) == len(requests)
    return dict(requests=len(baseline), workload_counts=dict(histogram),
                baseline_p50_ms=median(baseline), estimated_p50_ms=median(estimated),
                estimated_p50_reduction=1 - median(estimated) / median(baseline))


if __name__ == '__main__':
    raw = SOURCE.read_bytes()
    groups = json.loads(raw)['groups']
    result = dict(
        source=SOURCE.relative_to(ROOT).as_posix(), source_sha256=sha256(raw).hexdigest(),
        assumptions='Offline scenario only. Per-episode empty LRU200; all 9-image requests assumed eligible. '
                    'Image JPEG SHA identifies repeated slots. Batched visual cost proportional to padded rows. '
                    'Zero lookup, copies, reconstruction or padding overhead. No quality or GPU speed measurement.',
        groups={key: estimate(groups[key]) for key in ('awq_candidate', 'gptq_candidate')})
    with OUTPUT.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(result['groups'])
