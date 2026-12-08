"""Serial GM baseline/cache replay of frozen consecutive real navigation histories.

Twelve held-out cases, observed Token IDs and case-cold cache. No SR/SPL, no mixing
with one-per-case100 replay. Default mode is CPU-only preflight.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback

from navigation_stage2_common import ROOT,SOURCES,read,digest
import run_navigation_latency_study_20261120 as fixed
from run_w4a8_decode_same100_20261204 import save,utc,stop,project,fixed_binding,audit_launch,augment_rows,LOCKS
from run_w4a8_gm_cache_replay_20261204 import declared_sources, warmup_cache_gate
from audit_w4a8_next_fusion_replay_20261204 import audit_fusion_launch,verify_fusion_requests,compare_engine

BASE=ROOT/'logs/navigation_w4a8_next_20261204'

PURE='serve_navigation_w4a8_decode_groupmajor_20261204.py'
SERVICES=dict(strictvision='serve_navigation_w4a8_gm_vision_strict_20261204.py',
              pixels='serve_navigation_w4a8_gm_cpu_pixels_20261204.py')


EXPECTED_SHA = {'awq':'2d23aa68d288637dd88d5674ecc8eaa54153aaad677c5b9779a7e7681fd679ed',
                'gptq':'4591f64664b01ee4e21e1df334bca73f15a8f03bfda2ddddb8ccb6cb89e9f694'}


def bundle_binding(bundle,algorithm):
    manifest=read(bundle/'manifest.json')
    assert bundle==BASE/f'bundle_{algorithm}_holdout12_history12_v1'
    assert digest(bundle/'manifest.json')==EXPECTED_SHA[algorithm]
    assert manifest['per_case_limit']==12 and manifest['actual_jpeg_sha256_all_match']
    assert manifest['generation']==dict(temperature=.3,top_p=.95,max_tokens=512,seed=7)
    assert manifest['source_model_weights_sha256']==fixed.FROZEN[algorithm]
    assert digest(project(manifest['source']))==manifest['source_result_sha256']
    assert digest(project(manifest['original100_source']))==manifest['original100_sha256']
    assert digest(project(manifest['pilot_source']))==manifest['pilot_sha256']
    assert digest(bundle/'image_evidence.json')==manifest['evidence_sha256']
    assert digest(ROOT/'checks/prepare_w4a8_next_holdout_20261204.py')==manifest['prep_source_sha256']
    excluded=set(map(str,read(project(manifest['pilot_source']))['episodes']))
    full=read(project(manifest['original100_source']))
    assert len(full['episodes'])==100 and len(excluded)==4
    ids=[str(e) for e in full['episodes'] if str(e) not in excluded][:12]
    assert ids==manifest['episodes']
    entries=manifest['entries']
    counts=Counter(e['episode_id'] for e in entries)
    assert list(counts)==ids and all(0<n<=12 for n in counts.values())
    assert [e['episode_id'] for e in entries]==[eid for eid in ids for _ in range(counts[eid])]
    for eid in ids:
        source=manifest['steps_sources'][eid]
        raw=project(source['path'])
        assert digest(raw)==source['sha256']
        calls=[row for line in raw.read_bytes().splitlines() if (row:=json.loads(line))['model_called']][:12]
        rows=[r for r in entries if r['episode_id']==eid]
        assert [(r['step'],r['images'],r['texts'],r['reference_output']) for r in rows]==[
            (r['step'],r['request_image_sha256'],r['request_text'],r['raw']) for r in calls]
    return manifest,dict(source=bundle.relative_to(ROOT).as_posix(),manifest_sha256=EXPECTED_SHA[algorithm],
        original_result_sha256=manifest['source_result_sha256'],requests=len(entries),episodes=ids,
        requests_per_case=dict(counts),selection=manifest['selection'])


def formal_cache_audit(service,kind,rows):
    receipts=[];resets=[];previous=None
    launch=read(service/'launch.json')
    jpeg=launch.get('jpeg_preprocess_contract')
    tier=launch.get('vision_cache_contract',{}).get('storage')=='gpu_hot64_cpu_cold'
    if jpeg:
        assert jpeg['schema']=='w4a8_case_local_native_jpeg_and_preprocess/v1'
        for i in (0,1):
            gate=read(service/f'jpeg_preprocess_{i:04d}.json')
            assert gate['index']==i and gate['independent_native_bitwise_check']
    if tier:
        install=read(service/'vision_tiered_install.json')
        assert install['startup_budget_guard_passed'] and install['gpu_hot_budget_bytes']==375*2**20
        assert install['actual_gpu_cache_bytes_initial']==0
        image_bytes=4*300*2560*2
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
    for row in rows:
        index=row['timing_index'];epoch='replay_case_'+row['episode_id']
        if kind=='strictvision':
            path=service/f'vision_cache_request_{index:04d}.json';value=read(path)
            assert value['request_index']==index and value['mode']=='cpu' and value['cache_capacity']==200
            assert value['completed_host_model_forward'] and value['numerical_gate']=='not_performed_for_this_request'
            assert json.loads(value['epoch'])==epoch
            if 'selective_output_projection_work' in value:
                events=value['selective_output_projection_work']
                misses=value['encoded_distinct_misses']
                if value['cache_eligible'] and 0<misses<9:
                    assert len(events)==1 and events[0]['genuine_missing_images']==misses
                    assert events[0]['block_fc2_calls']==24 and events[0]['merger_fc2_calls']==4
                    assert value['native_encoded_image_slots']==misses and value['padding_image_slots']==0
                else:
                    assert not events
            if epoch!=previous:
                assert value['historical_hit_slots']==value['historical_hit_distinct']==0
                reset_path=service/f'vision_cache_reset_{index:04d}.json';reset=read(reset_path)
                assert reset['epoch']==value['epoch'] and reset['after']==dict(entries=0,bytes=0)
                resets.append(dict(source=reset_path.relative_to(ROOT).as_posix(),sha256=digest(reset_path),epoch=epoch))
        else:
            path=service/f'cpu_pixel_audit_{index:04d}.json';value=read(path)
            assert value['index']==index and value['epoch']==epoch and value['passed'] and not value['verify']
            assert value['scope']=='formal_no_tensor_scan'
            assert value['cache_after']['epoch']==epoch
            assert all(not image['actual_tensor_sha_performed'] and not image['native_recomputed'] for image in value['images'])
            if epoch!=previous:
                assert not value['images'][0]['hit'] and value['cache_before']['epoch']!=epoch
                resets.append(dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),epoch=epoch))
        if jpeg:
            jpeg_path=service/f'jpeg_preprocess_{index:04d}.json'
            j=read(jpeg_path)
            assert j['index']==index and j['epoch']==epoch and not j['independent_native_bitwise_check']
            assert 0<=j['decoded_hits']<=j['slots'] and 0<=j['prepared_hits']<=j['slots']
            assert j['prepared_slots']<=64 and j['prepared_bytes']<=jpeg['max_preprocess_bytes']
            if epoch!=previous:
                assert j['decoded_hits']==0 and j['prepared_hits']<=1
            value['jpeg_preprocessing']=dict(receipt=j,sha256=digest(jpeg_path),source=jpeg_path.relative_to(ROOT).as_posix())
        if tier and value['cache_eligible']:
            tier=value['tiered_cache']
            misses=value['encoded_distinct_misses']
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
        previous=epoch
        receipts.append(dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),receipt=value))
    assert len(resets)==12
    return dict(kind=kind,excluded_numeric_sources=warmup_cache_gate(service,kind),case_resets=resets,formal_receipts=receipts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',choices=('awq','gptq'),required=True)
    parser.add_argument('--candidate-kind',choices=tuple(SERVICES),default='strictvision')
    parser.add_argument('--candidate-service')
    parser.add_argument('--micro-evidence',help='Required when the selected winner includes the fused SiLU/A8 kernel')
    parser.add_argument('--silu-fixed-evidence',help='Complete same-checkpoint end-to-end token/latency comparison for the fused route')
    parser.add_argument('--bundle',required=True);parser.add_argument('--fixed-evidence',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--order',nargs='+',choices=('baseline','candidate'),default=['baseline','candidate'])
    parser.add_argument('--base-port',type=int,default=25620);parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    assert not(args.execute and args.check_only) and len(args.order)==2 and set(args.order)=={'baseline','candidate'}
    assert 1024<=args.base_port<65534
    run,bundle,study=map(project,(args.output,args.bundle,args.fixed_evidence))
    assert run.is_relative_to(BASE) and not run.exists()
    manifest,bundle_evidence=bundle_binding(bundle,args.algorithm);binding=fixed_binding(study,args.algorithm)
    candidate=Path(args.candidate_service or SERVICES[args.candidate_kind]).name
    assert candidate==args.candidate_service or args.candidate_service is None or project(args.candidate_service)==ROOT/'checks'/candidate
    candidate_sources=declared_sources(candidate)
    winner_receipt={}
    if run.name.startswith('holdout12_winner_'):
        lock_path=BASE/'winner_selected_before_holdout.json'
        selected=read(lock_path)
        assert selected['holdout_blind'] and selected['selected_service']=='checks/'+candidate
        assert selected['source_sha256']==candidate_sources[candidate]
        assert selected['holdout_manifest_sha256'][args.algorithm]==bundle_evidence['manifest_sha256']
        winner_receipt=dict(path=lock_path.relative_to(ROOT).as_posix(),sha256=digest(lock_path))

    use_fusion='navigation_w4a8_silu_fusion_runtime_20261204.py' in candidate_sources
    fusion_binding={}
    if use_fusion:
        assert args.micro_evidence and args.silu_fixed_evidence
        micro=project(args.micro_evidence)
        fixed_path=project(args.silu_fixed_evidence)
        if fixed_path.is_dir():
            fixed_path=fixed_path/'result.json'
        verified=read(fixed_path)
        assert verified['status']=='complete' and verified['fullmodel_output_gate']=='passed'
        assert '1_18' in verified['completed_cells']
        assert set(r['session']['prefill_mode'] for r in verified['sessions'])=={'original','fused_silu_a8'}
        for r in verified['sessions']:
            assert r['session']['algorithm']==args.algorithm and r['model_weights_sha256']==binding['model_weights_sha256']
            assert r['cells']['1_18']['n']>=10 and r['cells']['1_18']['output_sequences_identical']
            for src,h in r['service_sources_sha256'].items():
                assert digest(ROOT/'checks'/src)==h
        assert all(pair['exact_output_tokens_equal'] and pair['input_payload_equal'] for pair in verified['comparisons'])
        assert read(micro)['strict_gate_passed']
        fusion_binding=dict(micro_path=micro.relative_to(ROOT).as_posix(),micro_sha256=digest(micro),
                            fixed_result=fixed_path.relative_to(ROOT).as_posix(),fixed_sha256=digest(fixed_path))
    for name,expected in binding['service_source_sha256'].items():
        assert candidate_sources.get(name)==expected, 'Candidate changes frozen GM backbone: '+name
    sources=dict(binding['service_source_sha256']);sources.update(candidate_sources)
    for name in (Path(__file__).name,'run_w4a8_decode_same100_20261204.py','run_navigation_latency_study_20261120.py',
                 'replay_w4a8_same_payload_20261204.py','replay_w4a8_decode_same100_20261204.py',
                 'audit_w4a8_next_fusion_replay_20261204.py','navigation_w4a8_silu_evidence_20261204.py','replay_w4a8_next_holdout_20261204.py','prepare_w4a8_next_holdout_20261204.py','run_w4a8_gm_cache_replay_20261204.py',
                 'check_navigation_awq_dart_request.py','navigation_awq_dart_profiles.py','navigation_awq_dart_preflight.py'):
        sources[name]=digest(ROOT/'checks'/name)
    selection=ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
    assert digest(selection)==binding['selection_sha256']
    assert not any(name in sys.modules for name in ('torch','lmdeploy','triton'))
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,candidate_service=candidate,requests=bundle_evidence['requests'],
            fixed_binding=binding,bundle_binding=bundle_evidence,source_sha256=sources),ensure_ascii=False));return
    handles=[];results=[];created=False
    try:
        for name in LOCKS:
            handle=(ROOT/name).open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BaseException:handle.close();raise
            handles.append(handle)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not active,'Other GPU compute: '+active
        run.mkdir(parents=True);created=True
        for name,expected in sources.items():
            path=run/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/'checks'/name,path);assert digest(path)==expected
        save(run/'protocol.json',dict(created_utc=utc(),algorithm=args.algorithm,order=args.order,candidate_kind=args.candidate_kind,
            candidate_service=candidate,source_sha256=sources,fixed_binding=binding,fusion_binding=fusion_binding,winner_selection=winner_receipt,bundle_binding=bundle_evidence,
            warmups='Two original natural shape smokes only, excluded indices0/1',timing_start=2,timing_end_exclusive=2+len(manifest['entries']),
            generation=dict(temperature=.3,top_p=.95,max_tokens=512,seed=7,natural_eos=True,return_token_ids=True),
            scope='Consecutive fixed real histories across twelve held-out cases; per-case cache reset; no closed-loop actions or SR/SPL',
            token_observation='Actual API message.gen_tokens on both arms'))
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=utc(),locks=list(LOCKS)))
        signal.signal(signal.SIGTERM,stop)
        payloads={s:json.loads(fixed.prepare_input(1.,s,'navigation')[-1]) for s in (0,1)}
        for ordinal,arm in enumerate(args.order):
            for name,expected in sources.items():assert digest(ROOT/'checks'/name)==expected
            assert digest(bundle/'manifest.json')==bundle_evidence['manifest_sha256']
            directory=run/f'{ordinal:02d}_{arm}';service=directory/'service';service.mkdir(parents=True)
            port=args.base_port+ordinal;entry=PURE if arm=='baseline' else candidate
            active_binding=dict(binding,service_source_sha256=binding['service_source_sha256'] if arm=='baseline' else candidate_sources)
            save(run/'status.json',dict(status='running',current=arm,completed=len(results),utc=utc()))
            plan=[dict(phase='input_warmup',sample=s,tokens=0,repeat=0) for s in (0,1)]
            plan += [dict(phase='measured_payload',episode_id=e['episode_id'],step=e['step']) for e in manifest['entries']]
            plan += [dict(phase='flush',sample=0,tokens=0,repeat=0)]
            save(service/'request_plan.json',plan)
            command=[fixed.PYTHON,'-B','-u',str(ROOT/'checks'/entry),'--algorithm',args.algorithm,'--decode-mode','groupmajor_dp4a_bn16',
                '--selection',str(selection),'--run-dir',str(service),'--port',str(port)]
            if arm=='candidate' and use_fusion:
                assert digest(micro)==fusion_binding['micro_sha256'] and digest(fixed_path)==fusion_binding['fixed_sha256']
                command+=['--silu-mode','fused_silu_a8','--micro-evidence',str(micro)]
            if arm=='candidate':command += ['--vision-cache','cpu'] if args.candidate_kind=='strictvision' else ['--pixel-audit','warmups']
            env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_')}
            env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1');env['PATH']='/usr/lib/wsl/lib:'+env.get('PATH','')
            env.pop('DISPLAY',None);env.pop('CUDA_VISIBLE_DEVICES',None)
            child=sampler=client_process=None;memory_stream=None
            try:
                with socket.socket() as probe:
                    probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);probe.bind(('127.0.0.1',port))
                with (directory/'service_console.log').open('x') as console:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
                save(directory/'ownership.json',dict(pid=child.pid,process_group=child.pid,port=port,argv=command))
                deadline=time.monotonic()+args.startup_timeout;model='navigation-repair-'+args.algorithm+'_w4a8'
                while True:
                    assert child.poll() is None,'Service died during startup'
                    try:
                        with fixed.OPENER.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as response:
                            assert json.load(response)['data'][0]['id']==model
                        break
                    except OSError:
                        assert time.monotonic()<deadline,'Startup timeout';time.sleep(2)
                if arm=='candidate' and use_fusion:
                    launch,effective=audit_fusion_launch(service,active_binding)
                else:
                    launch,effective=audit_launch(service,'groupmajor_dp4a_bn16',active_binding)
                warm=[]
                for sample in (0,1):
                    value=fixed.request(port,model,dict(phase='input_warmup',sample=sample,tokens=0,repeat=0),payloads,'nonstream',0.)
                    assert value['response']['choices'][0]['finish_reason']=='stop'
                    warm.append(value);save(directory/'input_warmups.json',warm)
                if arm=='candidate':save(directory/'excluded_cache_gate.json',warmup_cache_gate(service,args.candidate_kind))
                memory_stream=(directory/'gpu_samples.csv').open('x')
                sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],
                    stdout=memory_stream,stderr=subprocess.DEVNULL,start_new_session=True)
                command=[fixed.PYTHON,'-B','-u',str(ROOT/'checks/replay_w4a8_next_holdout_20261204.py'),str(bundle),str(service),str(port),str(directory/'replay')]
                with (directory/'client_console.log').open('x') as console:
                    client_process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
                save(directory/'client_ownership.json',dict(pid=client_process.pid,process_group=client_process.pid,argv=command))
                while client_process.poll() is None:
                    assert child.poll() is None,'Service died during replay';time.sleep(.2)
                assert client_process.returncode==0,'Replay failed'
                fixed.stop_owned(sampler);sampler=None;memory_stream.close();memory_stream=None
                save(directory/'tail_request.json',fixed.request(port,model,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.))
                rows=[json.loads(line) for line in (directory/'replay/requests.jsonl').read_text().splitlines()]
                assert len(rows)==len(manifest['entries'])
                assert [(r['episode_id'],r['step']) for r in rows]==[(e['episode_id'],e['step']) for e in manifest['entries']]
                augment_rows(service,rows,2,'groupmajor_dp4a_bn16')
                fusion_receipts=verify_fusion_requests(service,rows) if arm=='candidate' and use_fusion else []
                times=[row['http_s'] for row in rows]
                memory=[float(line.split(',')[1]) for line in (directory/'gpu_samples.csv').read_text().splitlines() if len(line.split(','))>=3]
                assert memory
                if arm=='candidate' and launch.get('vision_cache_contract',{}).get('storage')=='gpu_hot64_cpu_cold':
                    assert max(memory)<=12288
                forwards=sum(row['actual_decode_forwards'] for row in rows)
                phase={name:dict(mean_ms=statistics.fmean(r[name] for r in rows),p50_ms=fixed.quantile([r[name] for r in rows],.5),p95_ms=fixed.quantile([r[name] for r in rows],.95))
                       for name in ('vision_ms','language_prefill_with_logits_ms','model_prefill_with_logits_ms','decode_with_logits_total_ms')}
                phase.update(actual_decode_forwards=forwards,decode_with_logits_ms_per_actual_forward=sum(row['decode_with_logits_total_ms'] for row in rows)/forwards)
                result=dict(status='complete',arm=arm,fusion_receipts=fusion_receipts,request_rows=rows,requests=len(rows),http_p50_s=statistics.median(times),
                    http_p95_s=fixed.quantile(times,.95),http_mean_s=statistics.fmean(times),sampled_whole_card_peak_mib=max(memory),phases=phase,
                    memory_window='200ms target whole-card sampling over formal replay client lifetime; excludes startup, two shape smokes and final flush',
                    cache_audit=formal_cache_audit(service,args.candidate_kind,rows) if arm=='candidate' else None,
                    timing_start=2,timing_end_exclusive=2+len(rows),engine=launch['engine'],recipe=launch['recipe'],effective_execution=effective,
                    model_weights_sha256=launch['model_weights_sha256'],service_sources_sha256=launch['sources_sha256'],source_directory=directory.relative_to(ROOT).as_posix())
                save(directory/'result.json',result);results.append(result);save(run/'completed.json',results)
                for name,expected in sources.items():assert digest(ROOT/'checks'/name)==expected
            finally:
                for process in (client_process,sampler,child):fixed.stop_owned(process)
                if memory_stream is not None:memory_stream.close()
                save(directory/'cleanup.json',dict(completed_utc=utc(),pid=child.pid if child else None))
        a=next(row for row in results if row['arm']=='baseline');b=next(row for row in results if row['arm']=='candidate')
        if use_fusion:
            compare_engine(a,b)
        else:
            assert a['engine']==b['engine'] and a['recipe']==b['recipe']
            assert a['effective_execution']['effective_engine_config']==b['effective_execution']['effective_engine_config']
        assert [row['input_sha256'] for row in a['request_rows']]==[row['input_sha256'] for row in b['request_rows']]
        pairs=[dict(episode_id=x['episode_id'],step=x['step'],input_sha256=x['input_sha256'],output_text_equal=x['output']==y['output'],
            output_token_ids_equal=x['output_token_ids']==y['output_token_ids'],usage_equal=x['usage']==y['usage'],finish_reason_equal=x['finish_reason']==y['finish_reason'],
            actual_decode_forwards_equal=x['actual_decode_forwards']==y['actual_decode_forwards'],baseline_http_s=x['http_s'],candidate_http_s=y['http_s'])
            for x,y in zip(a['request_rows'],b['request_rows'])]
        passed=all(all(row[key] for key in ('output_text_equal','output_token_ids_equal','usage_equal','finish_reason_equal','actual_decode_forwards_equal')) for row in pairs)
        comparison=dict(inputs_bytewise_identical=True,requests=len(pairs),pairs=pairs,output_equivalence_passed=passed,
            actual_token_ids_observed=True,p50_reduction_percent=100*(1-b['http_p50_s']/a['http_p50_s']),
            p95_reduction_percent=100*(1-b['http_p95_s']/a['http_p95_s']),mean_reduction_percent=100*(1-b['http_mean_s']/a['http_mean_s']))
        save(run/'result.json',dict(status='complete',algorithm=args.algorithm,candidate_kind=args.candidate_kind,sessions=results,comparison=comparison,
            completed_utc=utc(),scope='Identical consecutive real image histories; actual output Token IDs, text, usage and actual forwards compared; no SR/SPL'))
        save(run/'status.json',dict(status='complete',completed=2,output_equivalence_passed=passed,utc=utc()))
        print(json.dumps(dict(status='complete',output_equivalence_passed=passed,p50_reduction_percent=comparison['p50_reduction_percent'])),flush=True)
    except BaseException as error:
        if created:
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
            save(run/'status.json',dict(status='failed',completed=len(results),utc=utc()))
        raise
    finally:
        for handle in reversed(handles):fcntl.flock(handle,fcntl.LOCK_UN);handle.close()


if __name__=='__main__':main()
