"""Freeze the measured four-case candidate selected by its worst latency improvement before the reverse repeat."""
import argparse
import json
import os
from pathlib import Path
import statistics

from navigation_stage2_common import ROOT, digest, read
from run_navigation_latency_study_20261120 import utc


RUN = ROOT / 'logs/navigation_w4a16_latency_20261205'
OUT = RUN / 'pilot4_confirmation_selection_v1.json'


def metrics(result):
    requests=[]
    for name, expected in result['step_files_sha256'].items():
        path=ROOT/name
        assert digest(path)==expected
        with path.open() as raw:
            for line in raw:
                step=json.loads(line)
                if step['model_called']:
                    requests.append(step['model_request_s'])
    assert len(requests)==result['actual_model_calls']
    cuts=statistics.quantiles(requests,n=100,method='inclusive')
    values=(statistics.median(requests), cuts[94], statistics.fmean(requests))
    declared=(result['request_median_s'],result['request_p95_s'],result['request_total_s']/len(requests))
    assert all(abs(a-b)<1e-10 for a,b in zip(values,declared))
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    runs={}
    for folder in sorted(RUN.glob('pilot4_*_awq_gptq_v1')):
        status=folder/'result.json'
        if not status.exists() or read(status)['status']!='complete':continue
        protocol=read(folder/'protocol.json')
        assert protocol['stage']=='pilot4' and protocol['revision']==1 and protocol['algorithms']==['awq','gptq']
        runs[protocol['variant']]=folder
    if args.freeze:
        assert {'baseline','cache','cache_fast','kernel','combined','visual_miss_wide_fast','marlin',
                'marlin_visual_miss_wide_fast','fused36_visual_miss_wide_fast','combo23_visual_miss_wide_fast',
                'combo12_visual_miss_wide_fast','combo0compact_visual_miss_wide_fast'}<=runs.keys()
    rankings={}
    for algorithm in ('awq','gptq'):
        records={}
        for variant,folder in runs.items():
            rec=read(folder/algorithm/'chunk01/accepted.json')
            path=ROOT/rec['result_relative_to_root']
            assert digest(path)==rec['sha256'] and rec['algorithm']==algorithm and rec['variant']==variant
            d=read(path)
            assert tuple(str(x) for x in rec['episode_ids'])==('558','1164','591','1724') and d['case_count']==4
            records[variant]=(rec,d,metrics(d))
        _, baseline, denominator=records['baseline']
        required={e['episode_id'] for e in baseline['episodes'] if e['success']}
        ranking=[]
        for variant,(rec,d,values) in records.items():
            successes={e['episode_id'] for e in d['episodes'] if e['success']}
            losses=sorted(required-successes)
            eligible=not losses and d['error_count']==0 and not d['infrastructure_errors'] and not d['warmup_errors']
            gain=[100*(1-v/b) for v,b in zip(values,denominator)]
            ranking.append(dict(variant=variant,eligible=eligible,lost_original_successes=losses,
                                success_ids=sorted(successes),errors=d['error_count'],requests=d['actual_model_calls'],
                                latency_s=dict(zip(('p50','p95','mean'),values)),
                                gain_percent=dict(zip(('p50','p95','mean'),gain)),worst_gain_percent=min(gain),
                                whole_card_peak_mib=d['sampled_whole_card_peak_mib'],source=rec['result_relative_to_root'],
                                result_sha256=rec['sha256']))
        ranking.sort(key=lambda row:(not row['eligible'],-row['worst_gain_percent'],row['whole_card_peak_mib'],
                                     row['latency_s']['mean'],row['variant']))
        assert ranking[0]['eligible']
        rankings[algorithm]=dict(winner=ranking[0]['variant'],required_success_ids=sorted(required),ranking=ranking)
    result=dict(created_utc=utc(),roster=['558','1164','591','1724'],
                rule='Among complete v1 pilot candidates retaining every original success and with zero request errors, maximize min(relative P50, P95 and arithmetic mean latency reductions) per model; tied scores use lower sampled peak then lower mean.',
                reverse_confirmation='Frozen winner then fresh baseline, once per model on identical fixed four cases, revision 2.',
                models=rankings)
    if args.freeze:
        assert not OUT.exists()
        staged=OUT.with_name(OUT.name+'.'+str(os.getpid())+'.tmp')
        with staged.open('x') as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        staged.replace(OUT)
    for algorithm,rows in rankings.items():
        print(algorithm,rows['winner'],[(r['variant'],round(r['worst_gain_percent'],3)) for r in rows['ranking'] if r['eligible']])


if __name__=='__main__':
    main()
