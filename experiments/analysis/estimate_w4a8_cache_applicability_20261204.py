"""CPU-only ordered-input cache applicability estimate, never a performance run."""
from collections import Counter, OrderedDict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'reports/navigation_w4a8_cache_applicability_20261204.json'
VISION_CAPACITY = 200
JPEG_CAPACITY = 64


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simulate(calls):
    vision=OrderedDict(); decoded=OrderedDict(); prepared=OrderedDict(); totals=Counter(); hist=Counter()
    for row in calls:
        keys=row['images']; unique=list(dict.fromkeys(keys)); hist[len(keys)]+=1
        totals['requests']+=1; totals['image_slots']+=len(keys)
        totals['within_request_duplicate_slots']+=len(keys)-len(unique)
        if len(keys)==9:
            totals['visual_eligible_requests']+=1; totals['visual_eligible_slots']+=len(keys)
            # TieredLRU.lookup protects all current keys, touches distinct hits,
            # then put inserts distinct misses; final touch_slots restores order.
            hits={key for key in unique if key in vision}
            for key in unique:
                if key in hits: vision.move_to_end(key)
            missing=[key for key in unique if key not in hits]
            totals['visual_historical_hit_slots']+=sum(key in hits for key in keys)
            totals['visual_historical_hit_distinct']+=len(hits)
            totals['visual_encoded_distinct_misses']+=len(missing)
            totals['visual_within_request_deduplicated_miss_slots']+=sum(key not in hits for key in keys)-len(missing)
            for key in missing:
                if len(vision)==VISION_CAPACITY:
                    victim=next(k for k in vision if k not in unique)
                    del vision[victim]; totals['visual_evictions']+=1
                vision[key]=None
            for key in keys: vision.move_to_end(key)
        # Exact frozen JPEG conversion ordering: all get calls run before any
        # new put. Duplicate absent slots cannot become a decode hit in this request.
        decode_hits=[]
        for key in keys:
            hit=key in decoded; decode_hits.append(hit)
            if hit: decoded.move_to_end(key)
        for key,hit in zip(keys,decode_hits):
            if not hit and key not in decoded:
                decoded[key]=None
                while len(decoded)>JPEG_CAPACITY: decoded.popitem(last=False)
        totals['jpeg_decode64_historical_hit_slots']+=sum(decode_hits)
        # The prepared-input LRU is sequential within a request. At the frozen
        # 640x480 geometry, 64 prepared images fit its 480MiB byte budget; we
        # model only the 64-key limit, not any unobserved alternate grid sizes.
        previous=set(prepared)
        for key in keys:
            if key in prepared:
                totals['jpeg_prepared64_hit_slots']+=1
                totals['jpeg_prepared64_historical_hit_slots' if key in previous else 'jpeg_prepared64_within_request_hit_slots']+=1
                prepared.move_to_end(key)
            else:
                prepared[key]=None
                while len(prepared)>JPEG_CAPACITY: prepared.popitem(last=False)
        assert len(vision)<=200 and len(decoded)<=64 and len(prepared)<=64
    # Emit explicit zeros for comparisons, including very short cases.
    for key in ('visual_historical_hit_slots','visual_eligible_requests','visual_eligible_slots',
                'visual_encoded_distinct_misses','visual_historical_hit_distinct','visual_evictions',
                'visual_within_request_deduplicated_miss_slots','jpeg_decode64_historical_hit_slots',
                'jpeg_prepared64_hit_slots','jpeg_prepared64_historical_hit_slots','jpeg_prepared64_within_request_hit_slots'):
        totals[key]+=0
    totals['visual_potential_saved_slots']=totals['visual_historical_hit_slots']+totals['visual_within_request_deduplicated_miss_slots']
    assert totals['visual_encoded_distinct_misses']+totals['visual_potential_saved_slots']==totals['visual_eligible_slots']
    return dict(counts=dict(totals),image_count_distribution={str(k):v for k,v in sorted(hist.items())},rates=rates(totals))


def rates(counts):
    slots=counts['image_slots']; eligible=counts['visual_eligible_slots']
    return dict(visual_historical_hit_slots_over_all_slots=counts['visual_historical_hit_slots']/slots,
        visual_historical_hit_slots_over_eligible_slots=counts['visual_historical_hit_slots']/eligible if eligible else None,
        visual_potential_saved_slots_over_all_slots=counts['visual_potential_saved_slots']/slots,
        jpeg_decode64_historical_hit_slots_over_all_slots=counts['jpeg_decode64_historical_hit_slots']/slots,
        jpeg_prepared64_total_hit_slots_over_all_slots=counts['jpeg_prepared64_hit_slots']/slots,
        jpeg_prepared64_historical_hit_slots_over_all_slots=counts['jpeg_prepared64_historical_hit_slots']/slots)


def aggregate(per_case):
    totals=Counter(); images=Counter()
    for case in per_case:
        totals.update(case['counts']); images.update(case['image_count_distribution'])
    medians={key:statistics.median(c['rates'][key] for c in per_case if c['rates'][key] is not None)
             for key in per_case[0]['rates']}
    means={key:statistics.fmean(c['rates'][key] for c in per_case if c['rates'][key] is not None)
           for key in per_case[0]['rates']}
    return dict(cases=len(per_case),episode_ids=[c['episode_id'] for c in per_case],counts=dict(totals),
        image_count_distribution=dict(sorted(images.items())),pooled_slot_weighted_rates=rates(totals),
        median_case_rates=medians,mean_case_equal_weight_rates=means,
        cases_without_visual_eligible_requests=sum(c['counts']['visual_eligible_requests']==0 for c in per_case))


def main():
    assert not OUTPUT.exists(), 'New evidence must not overwrite a frozen report'
    if hasattr(os,'sched_getaffinity'):
        allowed=os.sched_getaffinity(0);os.sched_setaffinity(0,{max(allowed)})
    roster_path=ROOT/'data/baseline/navigation_quant_20261201/same100.json';roster=read(roster_path)
    ids=list(map(str,roster['episodes'])); assert len(ids)==len(set(ids))==100
    pilot_path=ROOT/'logs/navigation_w4a8_decode_20261204/navigation4_groupmajor_v1/manifest.json'
    pilot=list(map(str,read(pilot_path)['episodes'])); assert pilot==['558','1164','591','1724']
    evidence={str(p.relative_to(ROOT)):sha(p) for p in (roster_path,pilot_path)};algorithms={}
    for algorithm in ('awq','gptq'):
        path=ROOT/f'logs/navigation_w4a8_vision_reuse_20261204/bundle_{algorithm}_one_per_case_v1/manifest.json'
        manifest=read(path);assert manifest['algorithm']==algorithm and manifest['episodes']==ids
        assert manifest['roster_sha256']==evidence[str(roster_path.relative_to(ROOT))]
        assert sha(ROOT/manifest['source'])==manifest['source_result_sha256']
        evidence[str(path.relative_to(ROOT))]=sha(path)
        holdout_path=ROOT/f'logs/navigation_w4a8_next_20261204/bundle_{algorithm}_holdout12_history12_v1/manifest.json'
        holdout=read(holdout_path);assert holdout['per_case_limit']==12
        assert holdout['episodes']==[eid for eid in ids if eid not in pilot][:12]
        evidence[str(holdout_path.relative_to(ROOT))]=sha(holdout_path)
        full=[]; short=[]; sources=[]
        for ordinal,entry in enumerate(manifest['entries']):
            eid=entry['episode_id'];assert eid==ids[ordinal]
            p=ROOT/entry['source_steps'];hasher=hashlib.sha256();calls=[];raw_count=0
            with p.open('rb') as stream:
                for line in stream:
                    hasher.update(line);row=json.loads(line);assert row['step']==raw_count;raw_count+=1
                    if row['model_called']:
                        assert str(row['episode_id'])==eid
                        images=row['request_image_sha256'];assert len(images)==row['image_count']
                        assert all(len(k)==64 and int(k,16)>=0 for k in images)
                        calls.append(dict(step=row['step'],images=images))
            assert hasher.hexdigest()==entry['source_steps_sha256'] and len(calls)==entry['model_call_count']
            chosen=calls[entry['selected_model_call_index']]
            assert chosen['step']==entry['step'] and chosen['images']==entry['images']
            stats=simulate(calls);full.append(dict(episode_id=eid,trajectory_id=entry['trajectory_id'],**stats))
            sources.append(dict(episode_id=eid,path=entry['source_steps'],sha256=hasher.hexdigest(),requests=len(calls)))
            if eid in holdout['episodes']:
                selected=[r for r in holdout['entries'] if r['episode_id']==eid]
                assert [(r['step'],r['images']) for r in selected]==[(r['step'],r['images']) for r in calls[:12]]
                short.append(dict(episode_id=eid,trajectory_id=entry['trajectory_id'],**simulate(calls[:12])))
            if ordinal%10==9:print(algorithm,'cases_checked',ordinal+1,flush=True)
            time.sleep(.03)
        assert sum(c['counts']['requests'] for c in short)==len(holdout['entries'])
        scopes=dict(all100_full_history=aggregate(full),pilot4_full_history=aggregate([c for c in full if c['episode_id'] in pilot]),
            holdout12_prefix12=aggregate(short),holdout12_full_history=aggregate([c for c in full if c['episode_id'] in holdout['episodes']]))
        algorithms[algorithm]=dict(scopes=scopes,per_case_full_history=full,per_case_holdout_prefix=short,steps_sources=sources,
            source_model_weights_sha256=manifest['source_model_weights_sha256'])
    assert not any(n in sys.modules for n in ('torch','lmdeploy','triton'))
    source_names=['navigation_vision_tiered_lru_20261204.py','navigation_vision_tiered_helper_20261204.py',
                  'navigation_vision_cache_strict_padding_20261204.py','navigation_w4a8_jpeg_preprocess_next_20261204.py']
    result=dict(schema='historical_ordered_request_cache_applicability/v1',gpu_started=False,
        scope='Frozen historical candidate-W4A8 100-case request sequences; input-key simulation only, not a new 100-case latency/quality/navigation experiment',
        policy=dict(case_cold=True,visual_total_lru_capacity=200,visual_eligibility_proxy='image_count==9; native route additionally requires all grids=(1,30,40)',
            visual_noneligible='no lookup and no population',visual_hit_definition='resident before current request, counted by original image slots',
            jpeg_capacity=64,jpeg_decode_order='all lookups first, then insert absent JPEG keys; no within-request decode hits on absent duplicates',
            jpeg_prepared_order='sequential lookup/insert; report historical and within-request separately',
            prepared_bytes_assumption='At frozen 640x480 geometry, 64 native prepared images fit 480MiB. This key simulation does not inspect tensor bytes or alternative grid sizes.'),
        limitations=['JPEG SHA equality is used as a surrogate for the visual RGB+processor+grid+model identity; equal JPEG bytes imply equal decoded RGB under the same decoder, but different JPEG bytes can decode to identical RGB and their visual reuse is not counted.',
            'Actual visual admission also depends on native grid and immutable processor/model configuration. No images were decoded and no raw feature tensors were inspected in this simulation.',
            'JPEG byte SHA is equivalent for equality comparison to complete fixed-prefix standard-base64 data-URI SHA; per-image options and processor namespace are assumed unchanged under the frozen policy.',
            'No estimated speedup, new HTTP latency, SR or SPL is produced. GPU hot64 transfer costs, preprocessing/copy/hash costs and kernel work are not performance-modeled.',
            'All history, including failed cases, is retained. The four pilots are not the first four original100 cases; twelve prefix histories are short windows and may have different cache locality.'],
        metric_note='Pooled rate sums hit slots/all slots. Median case rate gives each case one observation; visual eligible-only median excludes zero-eligible cases. Rates are fractions, not percent.',
        evidence_sha256=evidence,simulation_source_sha256=sha(Path(__file__)),
        policy_sources_sha256={n:sha(ROOT/'checks'/n) for n in source_names},algorithms=algorithms)
    OUTPUT.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='complete',gpu_started=False,output=OUTPUT.relative_to(ROOT).as_posix(),
        summaries={a:{s:dict(requests=v['counts']['requests'],slots=v['counts']['image_slots'],pooled=v['pooled_slot_weighted_rates'],median_case=v['median_case_rates']) for s,v in r['scopes'].items()} for a,r in algorithms.items()}),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
