"""Summarize and verify paired closed-loop and disjoint-history W4A8 latency evidence."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import random
import statistics as st

from summarize_navigation_w4a8_decode_followup_20261204 import ROOT, digest, quantile, read, rel, session_audit

NEXT=ROOT/'logs/navigation_w4a8_next_20261204'
BASE=ROOT/'logs/navigation_w4a8_decode_20261204/navigation4_groupmajor_v1'


def source(path):
    return dict(file=rel(path),sha256=digest(path))


def reduced(old,new):
    return 100*(1-new/old)


def stage(rows,nav):
    def avg(key):
        return st.fmean(r[key] for r in rows)
    n=len(rows)
    ms=1000*avg('http_s')
    charge=avg('decode_with_logits_total_ms')
    vis=avg('vision_ms')
    lang=avg('language_prefill_with_logits_ms')
    forwards=sum(r['actual_decode_forwards'] for r in rows)
    return dict(requests=n,mean_returned_tokens=st.fmean(r['completion_tokens'] if nav else r['usage']['completion_tokens'] for r in rows),
                vision_ms=vis,language_prefill_ms=lang,model_prefill_ms=avg('model_prefill_with_logits_ms'),
                decode_mean_forward_count=forwards/n,decode_ms_per_forward=charge*n/forwards,decode_ms=charge,
                residual_ms=ms-vis-lang-charge,step_total_ms=ms)


def closed(path,method):
    cohort=read(path/'result.json')
    assert cohort['status']=='complete'
    raw=next(s for s in cohort['sessions'] if s['session']['algorithm']==method)
    audited=session_audit(path,raw)
    out={k:audited[k] for k in ('case_count','success_count','sr','spl','http_p50_s','http_p95_s','sampled_whole_card_peak_mib')}
    out.update(source=source(path/raw['directory']/'result.json'),stages=stage(audited['requests'],True),
               weights=raw['model_weights_sha256'],case_order=[r['episode_id'] for r in raw['episodes']],
               cases=[{k:r[k] for k in ('episode_id','success','spl','steps','actual_model_calls')} for r in raw['episodes']],
               service_source=raw['session']['service_entry'],request_step_sources=raw['step_files_sha256'],
               per_case_p50={r['episode_id']:r['phase_metrics']['http_s']['p50'] for r in audited['cases']})
    out['trajectory_hashes']={eid:{k:entry[k] for k in ('initial_input_sha256','action_sequence_sha256','model_outputs_sha256','complete_semantic_trajectory_sha256')}
                              for eid,entry in raw['trajectory_evidence'].items()}
    out['ordered_real_inputs_outputs_sha256']={}
    for eid in out['case_order']:
        step_path=path/raw['directory']/'navigation'/('episode_'+eid)/'steps.jsonl'
        assert digest(step_path)==raw['step_files_sha256'][rel(step_path)]
        signature=sha256()
        for line in step_path.read_bytes().splitlines():
            row=json.loads(line)
            if row['model_called']:
                fields=[row[k] for k in ('step','request_text','request_image_sha256','raw','usage')]
                signature.update(json.dumps(fields,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()+b'\n')
        out['ordered_real_inputs_outputs_sha256'][eid]=signature.hexdigest()
    if path!=BASE:
        comparison=raw['paired_comparison']
        assert comparison['paired_quality_gate_passed'] and all(comparison[k] for k in ('all_initial_inputs_equal','all_actions_equal','all_model_outputs_equal','all_semantic_trajectories_equal'))
        out['comparison']={k:v for k,v in comparison.items() if k!='episodes'}
        cache=raw['cache_audit']
        assert cache['numerical_gate_passed'] and cache['strict_bitwise_feature_gate']
        receipts=[r['receipt'] for r in cache['formal_request_receipts']]
        out['cache']=dict(contract=cache['contract'],feature_hit_slots=sum(r['historical_hit_slots'] for r in receipts),
                          image_slots=sum(r['image_slots'] for r in receipts),max_cache_bytes=max(r['cache_bytes'] for r in receipts),
                          largest_cpu_to_gpu_request_bytes=max(r['h2d_feature_bytes'] for r in receipts),
                          transfer_bytes_to_gpu=sum(r['h2d_feature_bytes'] for r in receipts),
                          transfer_bytes_to_cpu=sum(r['d2h_feature_bytes'] for r in receipts),
                          cache_epochs=len(cache['case_cache_reset_receipts']),numerical_gate_sources=cache['numerical_sources'])
        tiered=[r['tiered_cache']['after'] for r in receipts if 'tiered_cache' in r]
        if tiered:
            out['cache']['gpu_hot']=dict(max_entries=64,total_capacity=200,logical_byte_limit=375*2**20,
                    observed_peak_logical_gpu_bytes=max(t['gpu_cache_bytes'] for t in tiered),
                    observed_peak_logical_cpu_bytes=max(t['cpu_cache_bytes'] for t in tiered))
        jpeg=sorted((path/raw['directory']/'service').glob('jpeg_preprocess_*.json'))
        if jpeg:
            J=[read(p) for p in jpeg]
            formal=[r for r in J if 4<=r['index']<raw['timing_end_exclusive']]
            assert len(formal)==len(receipts) and all(r['independent_native_bitwise_check'] for r in J[:2])
            out['cache']['jpeg_preprocess']=dict(decoded_hits=sum(r['decoded_hits'] for r in formal),
                    prepared_hits=sum(r['prepared_hits'] for r in formal),slots=sum(r['slots'] for r in formal),
                    measured_host_pixel_payload_peak_bytes=max(r['prepared_bytes'] for r in formal),
                    measured_decoded_image_storage_estimated_peak_bytes=max(r['decoded_cache_bytes'] for r in formal))
    return out


def holdout(path,method):
    record=read(path/'result.json')
    assert record['status']=='complete' and record['algorithm']==method
    comp=record['comparison']
    assert comp['actual_token_ids_observed'] and comp['output_equivalence_passed']
    sessions={row['arm']:row for row in record['sessions']}
    pair_rows=comp['pairs']
    episodes=list(dict.fromkeys(r['episode_id'] for r in pair_rows))
    assert len(episodes)==12
    by_case={key:[p for p in pair_rows if p['episode_id']==key] for key in episodes}
    def effect(pairs,q):
        return reduced(quantile([p['baseline_http_s'] for p in pairs],q),quantile([p['candidate_http_s'] for p in pairs],q))
    out=dict(source=source(path/'result.json'),order=read(path/'protocol.json')['order'],
             manifest=read(path/'protocol.json')['bundle_binding'],output_token_ids_equal=True,
             requests=len(pair_rows),paired_faster=sum(p['candidate_http_s']<p['baseline_http_s'] for p in pair_rows),
             p50_reduction_pct=effect(pair_rows,.5),p95_reduction_pct=effect(pair_rows,.95),
             per_case=[dict(episode_id=k,n=len(v),p50_reduction_pct=effect(v,.5)) for k,v in by_case.items()])
    rng=random.Random(409)
    simulated={.5:[],.95:[]}
    for _ in range(2000):
        keys=rng.choices(episodes,k=12)
        rows=[p for key in keys for p in by_case[key]]
        for q in simulated:
            simulated[q].append(effect(rows,q))
    out['cluster_bootstrap_95pct_case_mix']={str(q):[quantile(values,.025),quantile(values,.975)] for q,values in simulated.items()}
    for arm,s in sessions.items():
        rows=s['request_rows']
        out[arm]=dict(stages=stage(rows,False),http_p50_s=s['http_p50_s'],http_p95_s=s['http_p95_s'],
                      sampled_whole_card_peak_mib=s['sampled_whole_card_peak_mib'],
                      requests_matching_historical_output=sum(r['reference_text_equal'] for r in rows),
                      model_weights_sha256=s['model_weights_sha256'],source=source(ROOT/s['source_directory']/'result.json'))
        if arm=='candidate':
            out[arm]['cache_resets']=len(s['cache_audit']['case_resets'])
            assert out[arm]['cache_resets']==12
    subgroups={}
    for i,baseline in enumerate(sessions['baseline']['request_rows']):
        keys=[('first_call' if i==0 or baseline['episode_id']!=pair_rows[i-1]['episode_id'] else 'later_calls')]
        for key in keys:
            subgroups.setdefault(key,[]).append(pair_rows[i])
    out['cache_cold_vs_later']={k:dict(requests=len(v),p50_reduction_pct=effect(v,.5)) for k,v in subgroups.items()}
    return out


def screened():
    trials={}
    for folder in sorted(NEXT.iterdir()):
        result=folder/'result.json'
        if folder.name.startswith('bundle_') or not result.is_file():
            continue
        if folder.name.startswith(('gm_','silu_fixed','byte_fixed','awq_silu','awq_decode','awq_prefill')):
            blob=read(result)
            item=dict(source=source(result),status=blob['status'])
            if 'comparisons' in blob:
                item['comparisons']=[{k:v for k,v in pair.items() if k not in ('episodes',)} for pair in blob['comparisons']]
            if 'strict_gate_passed' in blob:
                item['strict_gate_passed']=blob['strict_gate_passed']
            trials[folder.name]=item
    miss=NEXT/'gm_padded4_awq_v1'/'early_quality_rejection.json'
    trials['approximate_feature_cache']=dict(source=source(miss),rejection=read(miss))
    return trials


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--awq',required=True)
    parser.add_argument('--gptq',required=True)
    parser.add_argument('--awq-holdout',required=True)
    parser.add_argument('--gptq-holdout',required=True)
    parser.add_argument('--awq-pure',required=True)
    parser.add_argument('--gptq-pure',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    results={}
    for method in ('awq','gptq'):
        baseline=closed(BASE,method)
        winner=closed(NEXT/getattr(args,method),method)
        extra=holdout(NEXT/getattr(args,method+'_holdout'),method)
        pure_path=NEXT/getattr(args,method+'_pure')/'result.json'
        pure=read(pure_path)
        assert pure['algorithm']==method and pure['status']=='complete' and pure['output_equivalence_passed']
        arm=pure['pure_session']
        assert arm['requests']==extra['requests'] and arm['model_weights_sha256']==baseline['weights']
        extra['pure_kernel']=dict(source=source(pure_path),stages=stage(arm['request_rows'],False),
             http_p50_s=arm['http_p50_s'],http_p95_s=arm['http_p95_s'],sampled_whole_card_peak_mib=arm['sampled_whole_card_peak_mib'],
             comparisons={k:{x:y for x,y in v.items() if x!='pairs'} for k,v in pure['comparisons'].items()},
             attribution=pure['attribution'],limitation=pure['limitation'])
        assert baseline['weights']==winner['weights']==extra['baseline']['model_weights_sha256']==extra['candidate']['model_weights_sha256']
        assert baseline['cases']==winner['cases'] and set(winner['case_order']).isdisjoint(extra['manifest']['episodes'])
        assert baseline['trajectory_hashes']==winner['trajectory_hashes']
        assert baseline['ordered_real_inputs_outputs_sha256']==winner['ordered_real_inputs_outputs_sha256']
        results[method]=dict(baseline=baseline,winner=winner,disjoint_replay=extra,
            closed_loop_vs_previous_best=dict(
                p50_reduction_pct=reduced(baseline['http_p50_s'],winner['http_p50_s']),
                p95_reduction_pct=reduced(baseline['http_p95_s'],winner['http_p95_s']),
                step_mean_reduction_pct=reduced(baseline['stages']['step_total_ms'],winner['stages']['step_total_ms']),
                matching_all_inputs_actions_outputs_usage_trajectories=True))
    applicability_path=ROOT/'reports/navigation_w4a8_cache_applicability_20261204.json'
    applicability=read(applicability_path)
    assert not applicability['gpu_started']
    applicability_summary=dict(source=source(applicability_path),limitations=applicability['limitations'],
                               scopes={k:v['scopes'] for k,v in applicability['algorithms'].items()})
    out=ROOT/'reports'/args.output
    assert out.parent==ROOT/'reports'
    with out.open('x',encoding='utf-8') as f:
        json.dump(dict(status='complete',comparison_baseline='groupmajor_dp4a_bn16+original expanded Prefill',
                      natural_navigation_cases_per_method=4,heldout_development_histories_per_method=12,
                      time_units='seconds for HTTP quantiles, milliseconds for phase means',source=source(Path(__file__).resolve()),cache_applicability=applicability_summary,selection=read(NEXT/'winner_selected_before_holdout.json'),selection_source=source(NEXT/'winner_selected_before_holdout.json'),screening_evidence=screened(),methods=results),
                  f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
