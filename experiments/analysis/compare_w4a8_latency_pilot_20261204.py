"""Compare completed, natural-EOS W4A8 navigation arms by actual requests and cases."""
import argparse
from collections import defaultdict, deque
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1]


def quantile(values, q):
    ordered = sorted(values)
    idx = (len(ordered)-1)*q
    lo = int(idx)
    return ordered[lo] + (idx-lo)*(ordered[math.ceil(idx)]-ordered[lo])


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def stage_means(directory, result, times):
    """Count every measured forward and attribute the output head to its own phase."""
    first = result['timing_navigation_first_actual_request']
    assert first + len(times) == result['timing_end_exclusive']
    sums = defaultdict(float)
    forwards = 0
    for index, seconds in enumerate(times, first):
        timing = json.loads((directory/'service'/f'timing_{index:03d}.json').read_bytes())
        assert timing['index'] == index
        steps = timing['steps']
        assert steps[0]['phase'] == 'prefill'
        prefill = steps[0]['timers']
        first_head = prefill['logits']['cuda_interval_ms']
        vision = prefill['vision']['cuda_interval_ms']
        language = prefill['language']['cuda_interval_ms'] + first_head
        decode = 0.
        for step in steps[1:]:
            assert step['phase'] == 'decode' and step['execution_mode'] == 'replay'
            timers = step['timers']
            decode += timers['model']['cuda_interval_ms'] + timers['logits']['cuda_interval_ms']
            forwards += 1
        sums['vision_ms'] += vision
        sums['language_prefill_ms'] += language
        sums['model_prefill_ms'] += prefill['model']['cuda_interval_ms'] + first_head
        sums['decode_total_ms'] += decode
        sums['residual_ms'] += 1000*seconds - vision - language - decode
        sums['http_ms'] += 1000*seconds
    assert forwards == result['stage_summary']['actual_decode_forwards']
    return dict(**{key: value / len(times) for key, value in sums.items()},
                model_calls=len(times), decode_forwards=forwards,
                avg_actual_decode_forwards=forwards/len(times),
                avg_returned_tokens=result['completion_tokens']/len(times),
                ms_per_actual_decode_forward=sums['decode_total_ms']/forwards)


def fetch(directory):
    result = json.loads((directory/'result.json').read_bytes())
    manifest = json.loads((directory/'case_manifest.json').read_bytes())
    assert result['case_count'] == len(manifest['episodes'])
    by_case = {}
    all_requests = []
    for eid in manifest['episodes']:
        case_dir = directory/'navigation'/('episode_'+str(eid))
        outcome = json.loads((case_dir/'result.json').read_bytes())
        trajectory = []
        texts = []
        requests = []
        for line in (case_dir/'steps.jsonl').read_bytes().splitlines():
            step = json.loads(line)
            trajectory.append([step['step'],step['before'],step['action'],step['after']])
            if not step['model_called']:
                continue
            identity = digest([step['request_text'],step['request_image_sha256']])
            output = digest([step['raw'],step['usage']['completion_tokens'],step['finish_reason']])
            texts.append(output)
            requests.append((str(eid),identity,output,step['model_request_s']))
        all_requests.extend(requests)
        by_case[str(eid)] = dict(count=len(requests), success=outcome['metrics']['success'],
                                 spl=outcome['metrics']['spl'], steps=outcome['steps'],
                                 trajectories=digest(trajectory), outputs=digest(texts),
                                 error_count=outcome['error_count'], median=median(r[3] for r in requests))
    values = [r[3] for r in all_requests]
    assert len(all_requests)==result['actual_model_calls']
    for observed,key in [(median(values),'request_median_s'),(quantile(values,.95),'request_p95_s')]:
        assert math.isclose(observed,result[key],abs_tol=1e-8,rel_tol=1e-8)
    return all_requests,by_case,dict(request_count=len(values),case_count=len(by_case),sr=result['sr'],spl=result['spl'],
                                    p50_s=median(values),p95_s=quantile(values,.95),mean_s=fmean(values),
                                    peak_mib=result['sampled_whole_card_peak_mib'],
                                    source=directory.relative_to(ROOT).as_posix(),weights_sha=result['model_weights_sha256'],
                                    error_count=result['error_count'],stage_means=stage_means(directory, result, values))


def compare(baseline,candidate):
    base_rows,base_cases,base = fetch(baseline)
    opt_rows,opt_cases,opt = fetch(candidate)
    assert base_cases.keys()==opt_cases.keys()
    assert base['weights_sha']==opt['weights_sha']
    pairs = []
    pool = defaultdict(deque)
    for eid,identity,output,time in base_rows:
        pool[eid,identity,output].append(time)
    for eid,identity,output,time in opt_rows:
        if pool[eid,identity,output]:
            pairs.append((pool[eid,identity,output].popleft(),time))
    reductions = {k:1-opt[k]/base[k] for k in ('p50_s','p95_s','mean_s')}
    cases = []
    for eid,b in base_cases.items():
        c = opt_cases[eid]
        cases.append(dict(episode_id=eid,base=b,candidate=c,p50_reduction=1-c['median']/b['median'],
                          same_trajectory=b['trajectories']==c['trajectories'],same_outputs=b['outputs']==c['outputs']))
    secondary = dict(request_pairs=len(pairs),description='Same episode, same exact input hashes, returned text/count and finish reason; chronological occurrence matched. Secondary only.')
    if pairs:
        b,c=zip(*pairs)
        secondary.update(baseline_p50=median(b),candidate_p50=median(c),reduction=1-median(c)/median(b))
    return dict(baseline=base,candidate=opt,relative_reduction=reductions,by_case=cases,
                same_path_cases=sum(c['same_trajectory'] for c in cases),
                same_output_cases=sum(c['same_outputs'] for c in cases),matched_payload_and_output=secondary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=compare(args.baseline.resolve(),args.candidate.resolve())
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='by_case'},ensure_ascii=True))
