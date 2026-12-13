"""Paired exploratory strict selective-projection visual cache over the verified GM BN16 Decode baseline.

The archived navigation runner supplies ownership, cleanup, natural request
timing and trajectory audits. A new service binding explicitly includes the
unaccepted cache extension; it does not pretend old fixed evidence validated
the cache. Every environment reset clears the CPU image cache via an epoch.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import traceback
from types import SimpleNamespace

import run_navigation_w4a8_opt_navigation_20261130 as old
import run_navigation_w4a8_decode_fixed_20261204 as decode_fixed
from run_navigation_w4a8_decode_navigation_20261204 import coverage as decode_coverage
from navigation_stage2_common import ROOT, read, digest
from run_navigation_w4a8_vision_baseline_20261204 import save, stop, LOCKS, BASE, ORIGINAL


def scoped_save(path, value):
    value=copy.deepcopy(value)
    if Path(path).name=='case_manifest.json':
        value['scope']='20261204 strict selective-projection visual cache plus exact-recipe GM BN16 Decode over frozen expanded W4A8, same paired roster'
    if Path(path).name=='result.json' and isinstance(value,dict):
        value['quality_scope']='Exploratory paired cache cohort; excluded warmup feature bytewise gate does not by itself establish all navigation input equality'
    save(path,value)


def cache_audit(directory,result):
    service=directory/'service'
    from navigation_vision_selective_gpu64_20261204 import contract
    actual_contract=read(service/'launch.json')['vision_cache_contract']
    assert actual_contract==contract('cpu')
    assert actual_contract['schema']=='navigation_vision_selective_gpu64_20261204/v1'
    from navigation_w4a8_jpeg_preprocess_next_20261204 import contract as jpeg_contract
    assert read(service/'launch.json')['jpeg_preprocess_contract']==jpeg_contract()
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
               0<=r['decoded_cache_bytes']<=64*640*480*4 and
               0<=r['prepared_bytes']<=480*2**20 and 0<=r['prepared_slots']<=64 for r in inputs)
    evidence=[row for row in inputs[4:]]
    offset=0;jpeg_epochs=[]
    for case,visual_reset in zip(result['episodes'],case_resets):
        case_rows=evidence[offset:offset+case['actual_model_calls']]
        assert case_rows and case_rows[0]['decoded_hits']<=1 and case_rows[0]['prepared_hits']<=1
        assert len({r['epoch'] for r in case_rows})==1
        epoch=case_rows[0]['epoch']
        assert epoch==visual_reset['epoch'] and epoch not in jpeg_epochs
        assert all(j['epoch']==v['receipt']['epoch'] and j['slots']==v['receipt']['image_slots']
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',default='logs/navigation_w4a8_decode_20261204/navigation4_groupmajor_v1')
    parser.add_argument('--output',default='logs/navigation_w4a8_next_20261204/gm_gpu64_jpeg4_v1')
    parser.add_argument('--groups',nargs='+',choices=['awq','gptq'],default=['awq','gptq'])
    parser.add_argument('--fixed-awq',default='logs/navigation_w4a8_decode_20261204/gm_fixed_awq_reverse_v1')
    parser.add_argument('--fixed-gptq',default='logs/navigation_w4a8_decode_20261204/gm_fixed_gptq_v1')
    parser.add_argument('--base-port',type=int,default=25480)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    import serve_navigation_w4a8_gm_gpu64_jpeg_next_20261204 as service_module
    baseline=old.project_path(args.baseline); run=old.project_path(args.output)
    assert run.is_relative_to(ROOT/'logs/navigation_w4a8_next_20261204') and not run.exists()
    source=read(baseline/'result.json'); assert source['status']=='complete'
    manifest=old.navigation.verify_manifest(baseline/'manifest.json')
    original=read(ORIGINAL/'protocol.json')
    sources={name:digest(ROOT/'checks'/name) for name in service_module.SOURCE_NAMES}
    sessions=[]; bindings=[]; controls=[]
    for algorithm in args.groups:
        control=next(r for r in source['sessions'] if r['session']['algorithm']==algorithm)
        previous=next(s for s in original['sessions'] if s['algorithm']==algorithm and s['arm']=='candidate')
        session=copy.deepcopy(previous)
        session.update(label=algorithm+'_gm_gpu64_jpeg',service_entry='checks/serve_navigation_w4a8_gm_gpu64_jpeg_next_20261204.py',
            extra_args=['--algorithm',algorithm,'--vision-cache','cpu','--selection',str(ROOT/session['selection'])])
        study=old.project_path(getattr(args,'fixed_'+algorithm))
        study_result=read(study/'result.json')
        assert study_result['status']=='complete' and study_result['fullmodel_output_gate']=='passed'
        pure=next(r for r in study_result['sessions'] if r['session']['decode_mode']=='groupmajor_dp4a_bn16')
        assert all(c['n']>=10 for c in pure['cells'].values())
        assert pure['model_weights_sha256']==control['model_weights_sha256']
        for name,sha in pure['service_sources_sha256'].items():
            assert digest(ROOT/'checks'/name)==sha,'Decode source changed since fixed gate: '+name
        binding=copy.deepcopy(control['fixed_evidence_binding'])
        binding.update(requested_engine=pure['engine'],effective_engine=pure['effective_execution']['effective_engine_config'],
            actual_input_tensors=study_result['actual_input_tensors'],decode_fixed_result_source=(study/'result.json').relative_to(ROOT).as_posix(),
            decode_fixed_result_sha256=digest(study/'result.json'))
        binding.update(source_sha256=sources,baseline_result_source=(baseline/control['directory']/'result.json').relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(baseline/control['directory']/'result.json'),
            new_extension_semantics='Pure GM BN16 Decode four-cell token-output gate passed; strict selective-projection visual cache requires all four feature tensors bytewise equal in 25 excluded warmup masks and paired trajectories; no relaxed tolerance.')
        sessions.append(session); bindings.append(binding); controls.append(control)
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,case_count=len(manifest['episodes']),sessions=sessions,source_sha256=sources),ensure_ascii=False))
        return
    locks=[]; completed=[]; comparisons=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+'); locks.append(h); fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute is active: '+compute
        assert shutil.disk_usage(ROOT).free>=10*1024**3
        run.mkdir(parents=True)
        frozen={'checks/'+name:sha for name,sha in sources.items()}
        for p in (Path(__file__).resolve(),ROOT/'checks/run_navigation_vision_evaluator_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_decode_fixed_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_decode_navigation_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_vision_baseline_20261204.py'):
            frozen[p.relative_to(ROOT).as_posix()]=digest(p)
        for name,sha in original['source_sha256'].items():
            assert digest(ROOT/name)==sha,'Backbone changed: '+name
            frozen[name]=sha
        for name,sha in frozen.items():
            dest=run/'source_snapshot'/name; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dest); assert digest(dest)==sha
        save(run/'manifest.json',manifest)
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),lock_paths=list(LOCKS)))
        save(run/'protocol.json',dict(created_utc=old.utc(),sessions=sessions,case_count=len(manifest['episodes']),
            source_sha256=frozen,baseline_result_source=(baseline/'result.json').relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(baseline/'result.json'),bindings=bindings,
            preregistered_quality_gate='Every paired episode: initial input, raw model output, primitive actions and complete semantic trajectory exact; no request/parser/truncation errors',
            speed_gate='Descriptive incremental improvement relative to frozen GM BN16; any positive P50/P95 change is reported with same-input confirmation, not a new >10% requirement',
            cache_epoch='Written before every real environment reset, including warmups; no cross-episode reuse',
            numerical_semantics='Strict FP16 visual feature reuse with padding limited to MLP/merger output projections; native/copy/cold/allhit and25 masks all require byte equality of four feature tensors, no change to quantization or navigation policy'))
        original_popen=subprocess.Popen
        def popen(command,**kwargs):
            output=None
            if 'checks/run_navigation_precision_diagnostic.py' in command:
                command=list(command)
                i=command.index('checks/run_navigation_precision_diagnostic.py')
                command[i]='checks/run_navigation_vision_evaluator_20261204.py'
                output=Path(command[command.index('--output')+1])
                command+=['--cache-service-dir',str(output.parent/'service')]
            child=original_popen(command,**kwargs)
            if output is not None:
                save(output.parent/'evaluator_effective_command.json',dict(argv=command,pid=child.pid,
                    wrapper_only_change='Write epoch at each real env.reset; original evaluator.main and author policy unchanged'))
            return child
        old.subprocess=SimpleNamespace(Popen=popen,STDOUT=subprocess.STDOUT)
        old.save=scoped_save
        old.matched.checked_read=decode_fixed.checked_read
        old.candidate_coverage=decode_coverage
        original_inspect_answer=old.inspect_answer
        signal.signal(signal.SIGTERM,stop)
        for number,(session,binding,control) in enumerate(zip(sessions,bindings,controls)):
            save(run/'status.json',dict(status='running',current=session['algorithm'],completed=len(completed),updated_utc=old.utc()))
            expected_smokes=read(baseline/control['directory']/'input_warmups.json')
            smoke_position=[0]
            def inspect_paired_smoke(answer):
                gate=original_inspect_answer(answer)
                expected=expected_smokes[smoke_position[0]]['response']
                same=answer['choices'][0]['message']['content']==expected['choices'][0]['message']['content'] and answer['usage']==expected['usage']
                gate['paired_fresh_baseline_output_and_usage_equal']=same
                gate['passed']=gate['passed'] and same
                smoke_position[0]+=1
                return gate
            old.inspect_answer=inspect_paired_smoke
            result=old.run_session(run,number,session,manifest,binding,args)
            directory=run/result['directory']
            result['cache_audit']=cache_audit(directory,result)
            result['decode_install']=read(directory/'service/w4a8_decode_install.json')
            result['decode_repack']=read(directory/'service/w4a8_decode_repack.json')
            comparison=old.navigation.compare_trajectories(control['trajectory_evidence'],result['trajectory_evidence'])
            smoke_equal=[]
            for sample in (0,1):
                a=read(baseline/control['directory']/'input_warmups.json')[sample]['response']
                b=read(directory/'input_warmups.json')[sample]['response']
                smoke_equal.append(a['choices'][0]['message']['content']==b['choices'][0]['message']['content'] and a['usage']==b['usage'])
            quality=all(comparison[k] for k in ('all_initial_inputs_equal','all_actions_equal','all_model_outputs_equal','all_semantic_trajectories_equal')) and result['passed_stability'] and all(smoke_equal)
            comparison.update(algorithm=session['algorithm'],paired_quality_gate_passed=quality,natural_smoke_outputs_equal=smoke_equal,
                baseline_http_p50_s=control['request_median_s'],candidate_http_p50_s=result['request_median_s'],
                baseline_http_p95_s=control['request_p95_s'],candidate_http_p95_s=result['request_p95_s'],
                p50_reduction_percent=100*(1-result['request_median_s']/control['request_median_s']),
                p95_reduction_percent=100*(1-result['request_p95_s']/control['request_p95_s']))
            comparison['incremental_p50_and_p95_improvement_observed']=comparison['p50_reduction_percent']>0 and comparison['p95_reduction_percent']>0
            comparison['incremental_p50_improvement_observed']=comparison['p50_reduction_percent']>0
            result['paired_comparison']=comparison
            save(directory/'result.json',result); completed.append(result); comparisons.append(comparison)
            save(run/'completed.json',completed)
            for name,sha in frozen.items(): assert digest(ROOT/name)==sha,'Source changed during run: '+name
        save(run/'result.json',dict(status='complete',completed_utc=old.utc(),sessions=completed,comparisons=comparisons,
            all_quality_gates_passed=all(c['paired_quality_gate_passed'] for c in comparisons),
            all_incremental_p50_improved=all(c['incremental_p50_improvement_observed'] for c in comparisons)))
        save(run/'status.json',dict(status='complete',completed=len(completed),updated_utc=old.utc()))
        print(json.dumps(dict(status='complete',comparisons=comparisons),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(completed),updated_utc=old.utc()))
        raise
    finally:
        for h in reversed(locks): fcntl.flock(h,fcntl.LOCK_UN); h.close()


if __name__=='__main__': main()
