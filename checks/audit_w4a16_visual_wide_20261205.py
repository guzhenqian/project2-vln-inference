"""Audit GPU64 feature and case-local JPEG receipts with a 200-slot CPU frontend."""
import json

from navigation_stage2_common import ROOT, digest, read


def canonical_epoch(raw):
    return json.dumps(raw,sort_keys=True,ensure_ascii=False,separators=(',',':'))


def audit_wide_cache(directory,result):
    return _audit(directory,result,200,1450*2**20)


def _audit(directory,result,expected_slots,expected_bytes):
    service=directory/'service'
    from navigation_vision_selective_gpu64_20261204 import contract
    actual_contract=read(service/'launch.json')['vision_cache_contract']
    assert actual_contract==contract('cpu')
    assert actual_contract['schema']=='navigation_vision_selective_gpu64_20261204/v1'
    from navigation_w4a8_jpeg_preprocess_next_20261204 import contract as jpeg_contract
    configured=read(service/'launch.json')['jpeg_preprocess_contract']
    assert configured==dict(jpeg_contract(),slots=expected_slots,max_preprocess_bytes=expected_bytes)
    cap,budget=configured['slots'],configured['max_preprocess_bytes']
    image_bytes=4*300*2560*2
    install=read(service/'vision_tiered_install.json')
    assert install['startup_budget_guard_passed'] and install['gpu_hot_budget_bytes']==375*2**20
    assert install['gpu_hot_capacity']==64 and install['total_capacity']==200
    assert install['whole_card_limit_bytes']==12*2**30
    assert install['startup_used_bytes']+install['gpu_hot_budget_bytes']+install['startup_transient_reserve_bytes']<=min(install['startup_total_bytes'],install['whole_card_limit_bytes'])
    copy_path=service/'vision_tiered_copy_gate_0001.json'
    copy_gate=read(copy_path)
    assert copy_gate['passed'] and copy_gate['fixture_hot_capacity']==2 and copy_gate['formal_hot_capacity']==64
    assert copy_gate['fixture_total_capacity']==9 and len(copy_gate['comparisons'])==9
    assert {row['image_slot'] for row in copy_gate['comparisons']}==set(range(9))
    assert all(row['comparison']['passed'] and len(row['comparison']['features'])==4 and
               all(f['finite'] and f['bitwise_equal'] and f['passed'] for f in row['comparison']['features'])
               for row in copy_gate['comparisons'])
    copied=copy_gate['transfer_stats']
    assert copied['promotions']>0 and copied['demotions']>0
    assert copied['h2d_feature_bytes']==copied['promotions']*image_bytes
    assert copied['d2h_feature_bytes']==copied['demotions']*image_bytes
    assert copied['d2d_feature_bytes']==9*image_bytes and copied['gpu_cache_bytes']==2*image_bytes
    assert result['sampled_whole_card_peak_mib']<=12288
    assert actual_contract['padding_buckets']==list(range(1,10))
    numeric=[read(service/f'vision_cache_numeric_{i:04d}.json') for i in (0,1)]
    assert all(r['passed'] and r['strict_bitwise_candidate'] for r in numeric),'Strict feature bytewise gate failed'
    assert all(r['native_repeat_bitwise']['passed'] and r['copy_only_bitwise']['passed'] for r in numeric)
    gates=numeric[1]['partial_hit_gates']
    assert len(gates)==25
    assert {(r['mask'],r['distinct_misses']) for r in gates}=={(m,n) for m in ('prefix','suffix','even_odd') for n in range(1,9)}|{('all_hit_after_mixed_shapes',0)}
    assert all(r['strict_passed'] for r in numeric[1]['partial_hit_gates'])
    receipts=[]
    for i in range(4,result['timing_end_exclusive']):
        matches=list(service.glob(f'vision_cache_request_{i:04d}.json'))
        assert len(matches)==1,('Missing cache request receipt',i)
        value=read(matches[0]); assert value['request_index']==i
        assert value['mode']=='cpu' and value['cache_capacity']==200 and value['completed_host_model_forward']
        assert value['numerical_gate']=='not_performed_for_this_request'
        events=value['selective_output_projection_work']
        misses=value['encoded_distinct_misses']
        if value['cache_eligible'] and 0 < misses < 9:
            assert len(events)==1
            event=events[0]
            assert event['genuine_missing_images']==misses
            assert event['block_fc2_calls']==24 and event['merger_fc2_calls']==4
            assert event['block_fc2_image_equivalents']==[0,3,3,3,6,6,6,8,8,9][misses]
            assert event['merger_fc2_image_equivalents']==[0,1,4,4,4,5,6,7,8,9][misses]
            assert value['native_encoded_image_slots']==misses and value['padding_image_slots']==0
        else:
            assert not events
        if value['cache_eligible']:
            tier=value['tiered_cache']
            assert tier['individual_owned_image_storage'] and tier['gpu_hot_capacity']==64 and tier['total_capacity']==200
            assert tier['storage']=='gpu_hot64_cpu_cold'
            after,delta=tier['after'],tier['delta']
            assert 0<=after['gpu_cache_entries']<=64 and 0<=after['cpu_cache_entries']
            assert after['gpu_cache_entries']+after['cpu_cache_entries']==value['cache_entries']<=200
            assert after['gpu_cache_bytes']==after['gpu_cache_entries']*image_bytes<=375*2**20
            assert after['cpu_cache_bytes']==after['cpu_cache_entries']*image_bytes
            assert after['cache_total_logical_bytes']==after['gpu_cache_bytes']+after['cpu_cache_bytes']==value['cache_bytes']
            assert after['gpu_budget_bytes']==375*2**20
            assert all(count>=0 for count in delta.values())
            assert delta['h2d_feature_bytes']==delta['promotions']*image_bytes==value['h2d_feature_bytes']
            assert delta['d2h_feature_bytes']==delta['demotions']*image_bytes==value['d2h_feature_bytes']
            assert delta['d2d_feature_bytes']==misses*image_bytes
            assert delta['gpu_hit_distinct']+delta['cpu_hit_distinct']==value['historical_hit_distinct']
        receipts.append(dict(source=matches[0].relative_to(ROOT).as_posix(),sha256=digest(matches[0]),receipt=value))
    offset=0; epochs=[]; case_resets=[]
    for case in result['episodes']:
        rows=receipts[offset:offset+case['actual_model_calls']]
        assert len(rows)==case['actual_model_calls'] and rows
        epoch=rows[0]['receipt']['epoch']
        assert all(r['receipt']['epoch']==epoch for r in rows) and epoch not in epochs
        first=rows[0]['receipt']; assert first['historical_hit_slots']==first['historical_hit_distinct']==0
        reset_path=service/f"vision_cache_reset_{first['request_index']:04d}.json"
        reset=read(reset_path)
        assert reset['epoch']==epoch and reset['after']==dict(entries=0,bytes=0)
        case_resets.append(dict(episode_id=case['episode_id'],first_request_index=first['request_index'],epoch=epoch,
            source=reset_path.relative_to(ROOT).as_posix(),sha256=digest(reset_path)))
        epochs.append(epoch); offset+=len(rows)
    assert offset==len(receipts)
    inputs=[read(service/f'jpeg_preprocess_{i:04d}.json') for i in range(result['timing_end_exclusive'])]
    assert all(row['index']==i and row['independent_native_bitwise_check']==(i<2) for i,row in enumerate(inputs))
    assert all(0<=r['decoded_hits']<=r['slots'] and 0<=r['prepared_hits']<=r['slots'] and
               0<=r['decoded_cache_bytes']<=cap*640*480*4 and
               0<=r['prepared_bytes']<=budget and 0<=r['prepared_slots']<=cap for r in inputs)
    evidence=[row for row in inputs[4:]]
    offset=0;jpeg_epochs=[]
    for case,visual_reset in zip(result['episodes'],case_resets):
        case_rows=evidence[offset:offset+case['actual_model_calls']]
        assert case_rows and case_rows[0]['decoded_hits']<=1 and case_rows[0]['prepared_hits']<=1
        assert len({r['epoch'] for r in case_rows})==1
        epoch=case_rows[0]['epoch']
        assert isinstance(epoch,(str,int)) and not isinstance(epoch,bool)
        assert canonical_epoch(epoch)==visual_reset['epoch'] and epoch not in jpeg_epochs
        assert all(canonical_epoch(j['epoch'])==v['receipt']['epoch'] and j['slots']==v['receipt']['image_slots']
                   for j,v in zip(case_rows,receipts[offset:offset+case['actual_model_calls']]))
        jpeg_epochs.append(epoch)
        offset+=len(case_rows)
    assert offset==len(evidence)
    tiers=[r['receipt']['tiered_cache'] for r in receipts if r['receipt']['cache_eligible']]
    assert tiers
    return dict(jpeg_inputs=[dict(index=r['index'],sha256=digest(service/f"jpeg_preprocess_{r['index']:04d}.json"),
                        decoded_hits=r['decoded_hits'],prepared_hits=r['prepared_hits'],
                        decoded_cache_bytes=r['decoded_cache_bytes'],prepared_bytes=r['prepared_bytes']) for r in inputs],
        jpeg_private_clone_bytes_recorded=False,
        jpeg_clone_scope='Frozen JPEG implementation clones native CPU tensors on cache insertion/handoff; cost is included in HTTP, but copy bytes are not separately instrumented and are not estimated here.',
        tiered_copy_gate=dict(source=copy_path.relative_to(ROOT).as_posix(),sha256=digest(copy_path),receipt=copy_gate),
        tiered_install=dict(source=(service/'vision_tiered_install.json').relative_to(ROOT).as_posix(),sha256=digest(service/'vision_tiered_install.json'),receipt=install),
        formal_tier_transfer_totals={key:sum(t['delta'][key] for t in tiers) for key in tiers[0]['delta']},
        formal_logical_gpu_cache_peak_mib=max(t['after']['gpu_cache_bytes'] for t in tiers)/2**20,
        formal_logical_cpu_feature_cache_peak_mib=max(t['after']['cpu_cache_bytes'] for t in tiers)/2**20,
        memory_scope='Logical GPU/CPU feature cache snapshots are separate from the sampled whole-card peak; excluded hot2 copy fixture is not the formal GPU64 policy.',
                numerical_gate_passed=True,strict_bitwise_feature_gate=all(r['strict_bitwise_candidate'] for r in numeric),
        numerical_sources=[dict(source=(service/f'vision_cache_numeric_{i:04d}.json').relative_to(ROOT).as_posix(),
                                sha256=digest(service/f'vision_cache_numeric_{i:04d}.json')) for i in (0,1)],
        case_cache_reset_receipts=case_resets,formal_request_receipts=receipts,
        contract=read(service/'launch.json')['vision_cache_contract'])
