"""Owned serial old/GM replay of one frozen natural request per development case.

CPU preflight is the default. This controller never imports a model runtime.
Only --execute starts owned services; all old experiments remain immutable.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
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
import urllib.request

from navigation_stage2_common import ROOT, read, digest
import run_navigation_latency_study_20261120 as fixed
import replay_w4a8_decode_same100_20261204 as client

BASE=ROOT/'logs/navigation_w4a8_vision_reuse_20261204'
SERVICE='serve_navigation_w4a8_decode_groupmajor_20261204.py'
MODES=('old_packed_mma','groupmajor_dp4a_bn16')
LOCKS=('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock')
ROSTER=ROOT/'data/baseline/navigation_quant_20261201/same100.json'


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def stop(signum,frame):
    raise KeyboardInterrupt('Controller signal '+str(signum))


def project(value):
    path=Path(value)
    path=(ROOT/path).resolve() if not path.is_absolute() else path.resolve()
    assert path.is_relative_to(ROOT) and path.name.lower()!='server.md'
    return path


def fixed_binding(path,algorithm):
    result=read(path/'result.json');protocol=read(path/'protocol.json')
    assert result['status']=='complete' and result['fullmodel_output_gate']=='passed'
    assert result['complete_four_cell_gate'] and set(result['completed_cells'])=={'0_18','0_64','1_18','1_64'}
    assert protocol['repeats']>=10 and protocol['warmups']>=2
    sessions={row['session']['decode_mode']:row for row in result['sessions']}
    assert set(MODES).issubset(sessions)
    for mode in MODES:
        row=sessions[mode]
        assert row['session']['algorithm']==algorithm
        assert row['session']['service_entry']=='checks/'+SERVICE
        assert row['model_weights_sha256']==fixed.FROZEN[algorithm]
        assert set(row['cells'])=={'0_18','0_64','1_18','1_64'}
        assert all(cell['n']>=10 and cell['output_sequences_identical'] for cell in row['cells'].values())
        assert row['decode_execution_audit']['passed'] and row['decode_install']['projection_count']==144
        for name,expected in row['service_sources_sha256'].items():
            assert digest(ROOT/'checks'/name)==expected, 'Frozen fullmodel source changed: '+name
        for item in row['decode_execution_audit']['receipts']:
            receipt_path=project(item['source'])
            assert digest(receipt_path)==item['sha256']
            receipt=read(receipt_path)
            assert receipt['new_decode_capture_module_count']==receipt['candidate_prefill_module_count']==144
            assert receipt['decode_mode']==mode and receipt['compile_cache_unchanged']
            assert receipt['decode_fallback_calls']==0 and not receipt['old_decode_graph_claim']
    a,b=[sessions[mode] for mode in MODES]
    assert a['service_sources_sha256']==b['service_sources_sha256']
    for cell in a['cells']:
        assert a['cells'][cell]['semantic_payload_sha256']==b['cells'][cell]['semantic_payload_sha256']
        assert a['cells'][cell]['output_tokens_sha256']==b['cells'][cell]['output_tokens_sha256']
    return dict(source=path.relative_to(ROOT).as_posix(),result_sha256=digest(path/'result.json'),
        protocol_sha256=digest(path/'protocol.json'),model_weights_sha256=a['model_weights_sha256'],
        service_source_sha256=a['service_sources_sha256'],selection_sha256=protocol['selection_sha256'],
        gate='Complete four cells x >=10 same input/output Token IDs and 144 actual captured projections')


def bundle_binding(bundle,algorithm):
    assert bundle.is_relative_to(BASE)
    manifest=read(bundle/'manifest.json');roster=read(ROSTER)
    frozen=read(bundle/'frozen.json')
    assert frozen['status']=='frozen' and frozen['unique_episodes']==frozen['requests']==100
    assert frozen['manifest_sha256']==digest(bundle/'manifest.json')
    assert frozen['selection_plan_sha256']==digest(bundle/'selection_plan.json')
    assert frozen['actual_jpeg_sha256_all_match'] and manifest['actual_jpeg_sha256_all_match']
    assert manifest['status']=='complete' and manifest['algorithm']==algorithm
    assert manifest['generation']==dict(temperature=.3,top_p=.95,max_tokens=512,seed=7)
    assert manifest['roster_sha256']==digest(ROSTER)
    assert digest(project(manifest['image_source_evidence']))==manifest['image_source_evidence_sha256']
    entries=manifest['entries'];episodes=[str(e) for e in roster['episodes']]
    assert len(entries)==len(set(entry['episode_id'] for entry in entries))==100
    assert [str(e) for e in manifest['episodes']]==episodes==[str(e['episode_id']) for e in entries]
    assert manifest['per_case_limit']==1 and manifest['source_model_weights_sha256']==fixed.FROZEN[algorithm]
    for index,entry in enumerate(entries):
        assert str(entry['trajectory_id'])==str(roster['trajectory_ids'][index])
        assert len(entry['texts'])==3 and 2<=len(entry['images'])<=9 and entry['prompt_tokens']<=3072
        assert len(entry['images'])>0 and entry['reference_completion_tokens']>0
        selection_digest=hashlib.sha256(('w4a8-confirm-v1|'+str(entry['episode_id'])).encode()).hexdigest()
        assert entry['selection_digest']==selection_digest
        assert entry['selected_model_call_index']==int(selection_digest,16)%entry['model_call_count']
        source=project(entry['source_steps'])
        assert digest(source)==entry['source_steps_sha256'], 'Frozen source trajectory changed'
    source=project(manifest['source'])
    source_result=source if source.is_file() else source/'result.json'
    assert digest(source_result)==manifest['source_result_sha256']
    return manifest,dict(source=bundle.relative_to(ROOT).as_posix(),manifest_sha256=digest(bundle/'manifest.json'),
        frozen_sha256=digest(bundle/'frozen.json'),selection_plan_sha256=digest(bundle/'selection_plan.json'),
        roster_sha256=digest(ROSTER),source_result_sha256=manifest['source_result_sha256'],
        ordered_episodes=episodes,requests=100)


def audit_launch(service,mode,binding):
    launch=read(service/'launch.json');effective=read(service/'effective_inprocess_engine.json')
    assert launch['decode_mode']==mode and launch['model_weights_sha256']==binding['model_weights_sha256']
    assert launch['sources_sha256']==binding['service_source_sha256']
    assert launch['selection_sha256']==binding['selection_sha256']
    assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
    assert effective['model_class'].endswith('W4A8DecodeCandidateModel')
    required=dict(dtype='float16',tp=1,dp=1,session_len=4096,max_batch_size=1,max_prefill_token_num=3072,
        num_gpu_blocks=64,block_size=64,prefill_interval=2,eager_mode=False,enable_prefix_caching=False,
        enable_microbatch=False,quant_policy=0,distributed_executor_backend='uni')
    for key,value in required.items():
        assert launch['engine'][key]==value==effective['effective_engine_config'][key]
    assert effective['effective_engine_config']['enable_mp_engine'] is False
    assert read(service/'execution_audit.json')['first_native_forward_verified']
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    install=read(service/'w4a8_decode_install.json')
    assert install['mode']==mode and install['projection_count']==144
    assert not install['weight_requantization'] and install['prefill_unchanged']
    if mode=='groupmajor_dp4a_bn16':
        repack=read(service/'w4a8_decode_repack.json')
        assert repack['decode_layout']=='group_major' and repack['projection_count']==144
        assert repack['all_actual_weight_buffers_byte_verified'] and repack['all_groupmajor_word_roundtrips_byte_verified']
        assert repack['original_weight_tensor_allocation_reused'] and repack['disk_checkpoint_unchanged']
    return launch,effective


def augment_rows(service,rows,offset,mode):
    for index,row in enumerate(rows,offset):
        path=service/f'timing_{index:03d}.json';timing=read(path);steps=timing['steps']
        assert timing['index']==index and steps[0]['phase']=='prefill'
        assert steps[0]['rows']==row['usage']['prompt_tokens']<=3072
        dec=steps[1:]
        assert dec and all(s['phase']=='decode' and s['rows']==1 and s['execution_mode']=='replay' for s in dec)
        assert len(steps)>=row['usage']['completion_tokens']
        receipt_path=service/f'w4a8_decode_execution_{index:03d}.json';receipt=read(receipt_path)
        assert receipt['index']==index and receipt['decode_mode']==mode
        assert receipt['new_decode_capture_module_count']==receipt['candidate_prefill_module_count']==144
        assert receipt['actual_decode_forwards']==len(dec) and receipt['compile_cache_unchanged']
        assert receipt['decode_fallback_calls']==0 and not receipt['old_decode_graph_claim']
        pre=steps[0]['timers'];logits=pre['logits']['cuda_interval_ms']
        row.update(timing_index=index,timing_source=path.relative_to(ROOT).as_posix(),timing_sha256=digest(path),
            decode_receipt_source=receipt_path.relative_to(ROOT).as_posix(),decode_receipt_sha256=digest(receipt_path),
            vision_ms=pre['vision']['cuda_interval_ms'],
            language_prefill_with_logits_ms=pre['language']['cuda_interval_ms']+logits,
            model_prefill_with_logits_ms=pre['model']['cuda_interval_ms']+logits,
            actual_decode_forwards=len(dec),decode_with_logits_total_ms=sum(
                s['timers']['model']['cuda_interval_ms']+s['timers']['logits']['cuda_interval_ms'] for s in dec))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',choices=['awq','gptq'],required=True)
    parser.add_argument('--bundle',required=True);parser.add_argument('--fixed-evidence',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=['groupmajor_dp4a_bn16','old_packed_mma'])
    parser.add_argument('--base-port',type=int,default=25340)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    assert not(args.execute and args.check_only) and len(args.modes)==2 and set(args.modes)==set(MODES)
    assert 1024<=args.base_port<65534
    run,bundle,evidence=map(project,(args.output,args.bundle,args.fixed_evidence))
    assert run.is_relative_to(BASE) and not run.exists()
    binding=fixed_binding(evidence,args.algorithm)
    manifest,bundle_receipt=bundle_binding(bundle,args.algorithm)
    selection=ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
    assert digest(selection)==binding['selection_sha256']
    assert not any(name in sys.modules for name in ('torch','lmdeploy','triton')), 'Controller must not import model libraries'
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,requests=100,modes=args.modes,
            fixed_binding=binding,bundle_binding=bundle_receipt),ensure_ascii=False));return
    locks=[];results=[];created=False
    try:
        for name in LOCKS:
            handle=(ROOT/name).open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BaseException:handle.close();raise
            locks.append(handle)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute: '+compute
        run.mkdir(parents=True);created=True
        sources=dict(binding['service_source_sha256'])
        for name in (Path(__file__).name,'replay_w4a8_decode_same100_20261204.py','replay_w4a8_same_payload_20261204.py',
                     'run_navigation_latency_study_20261120.py','check_navigation_awq_dart_request.py',
                     'navigation_awq_dart_profiles.py','navigation_awq_dart_preflight.py'):
            sources[name]=digest(ROOT/'checks'/name)
        for name,expected in sources.items():
            destination=run/'source_snapshot'/name;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/'checks'/name,destination);assert digest(destination)==expected
        save(run/'protocol.json',dict(created_utc=utc(),algorithm=args.algorithm,modes=args.modes,
            fixed_binding=binding,bundle_binding=bundle_receipt,source_sha256=sources,
            generation=dict(temperature=.3,top_p=.95,max_tokens=512,seed=7,natural_eos=True,return_token_ids=True),
            warmups='Two existing shape natural smokes plus first frozen bundle request twice; all excluded',
            timing_start=4,timing_end_exclusive=104,
            scope='Frozen actual inputs; one request per development100 case; no action feedback, SR or SPL',
            phases='Language/model Prefill and Decode each include their corresponding output-layer Logits; Decode uses actual forwards'))
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=utc(),locks=list(LOCKS)))
        signal.signal(signal.SIGTERM,stop)
        payloads={sample:json.loads(fixed.prepare_input(1.,sample,'navigation')[-1]) for sample in (0,1)}
        for ordinal,mode in enumerate(args.modes):
            for name,expected in sources.items():assert digest(ROOT/'checks'/name)==expected
            assert digest(bundle/'manifest.json')==bundle_receipt['manifest_sha256']
            assert digest(evidence/'result.json')==binding['result_sha256']
            port=args.base_port+ordinal
            directory=run/f'{ordinal:02d}_{mode}';service=directory/'service';service.mkdir(parents=True)
            save(run/'status.json',dict(status='running',current=mode,completed=len(results),utc=utc()))
            plan=[dict(phase='input_warmup',sample=s,tokens=0,repeat=0) for s in (0,1)]
            plan += [dict(phase='bundle_warmup',episode_id=manifest['entries'][0]['episode_id'],repeat=r) for r in range(2)]
            plan += [dict(phase='measured_payload',episode_id=e['episode_id'],step=e['step']) for e in manifest['entries']]
            plan += [dict(phase='flush',sample=0,tokens=0,repeat=0)]
            save(service/'request_plan.json',plan)
            command=[fixed.PYTHON,'-B','-u',str(ROOT/'checks'/SERVICE),'--algorithm',args.algorithm,
                '--selection',str(selection),'--decode-mode',mode,'--run-dir',str(service),'--port',str(port)]
            env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_')}
            env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1')
            env['PATH']='/usr/lib/wsl/lib:'+env.get('PATH','');env.pop('DISPLAY',None);env.pop('CUDA_VISIBLE_DEVICES',None)
            child=sampler=replay_process=None;memory_stream=None
            try:
                with socket.socket() as probe:
                    probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);probe.bind(('127.0.0.1',port))
                with (directory/'service_console.log').open('x') as console:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
                save(directory/'ownership.json',dict(service_pid=child.pid,service_process_group=child.pid,port=port,argv=command))
                deadline=time.monotonic()+args.startup_timeout;model='navigation-repair-'+args.algorithm+'_w4a8'
                while True:
                    assert child.poll() is None,'Service exited during startup'
                    try:
                        with fixed.OPENER.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as response:
                            assert json.load(response)['data'][0]['id']==model
                        break
                    except OSError:
                        assert time.monotonic()<deadline,'Startup timeout';time.sleep(2)
                launch,effective=audit_launch(service,mode,binding)
                warmups=[]
                for sample in (0,1):
                    row=fixed.request(port,model,dict(phase='input_warmup',sample=sample,tokens=0,repeat=0),payloads,'nonstream',0.)
                    assert row['response']['choices'][0]['finish_reason']=='stop' and row['response']['choices'][0]['message']['content']
                    warmups.append(row);save(directory/'shape_warmups.json',warmups)
                entry=manifest['entries'][0];uris=client.load_uris(bundle,[entry]);warm=[]
                for _ in range(2):warm.append(client.request_one(entry,uris,model,port,fixed.OPENER))
                save(directory/'bundle_warmups.json',warm);del uris
                memory_stream=(directory/'gpu_samples.csv').open('x')
                sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],
                    stdout=memory_stream,stderr=subprocess.DEVNULL,start_new_session=True)
                client_command=[fixed.PYTHON,'-B','-u',str(ROOT/'checks/replay_w4a8_decode_same100_20261204.py'),
                    str(bundle),str(service),str(port),str(directory/'replay')]
                with (directory/'client_console.log').open('x') as console:
                    replay_process=subprocess.Popen(client_command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
                save(directory/'client_ownership.json',dict(pid=replay_process.pid,process_group=replay_process.pid,argv=client_command))
                while replay_process.poll() is None:
                    assert child.poll() is None,'Service died during replay';time.sleep(.2)
                assert replay_process.returncode==0,'Replay client failed'
                fixed.stop_owned(sampler);sampler=None;memory_stream.close();memory_stream=None
                tail=fixed.request(port,model,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.)
                save(directory/'tail_request.json',tail)
                rows=[json.loads(line) for line in (directory/'replay/requests.jsonl').read_text(encoding='utf-8').splitlines()]
                assert len(rows)==100 and [row['episode_id'] for row in rows]==bundle_receipt['ordered_episodes']
                augment_rows(service,rows,4,mode)
                times=[row['http_s'] for row in rows]
                memory=[float(line.split(',')[1]) for line in (directory/'gpu_samples.csv').read_text().splitlines() if len(line.split(','))>=3]
                assert memory
                forwards=sum(row['actual_decode_forwards'] for row in rows)
                phases={key:dict(mean_ms=statistics.fmean(row[key] for row in rows),
                    p50_ms=fixed.quantile([row[key] for row in rows],.5),p95_ms=fixed.quantile([row[key] for row in rows],.95))
                    for key in ('vision_ms','language_prefill_with_logits_ms','model_prefill_with_logits_ms','decode_with_logits_total_ms')}
                phases.update(actual_decode_forwards=forwards,
                    decode_with_logits_ms_per_actual_forward=sum(row['decode_with_logits_total_ms'] for row in rows)/forwards)
                result=dict(status='complete',mode=mode,requests=100,request_rows=rows,
                    http_p50_s=statistics.median(times),http_p95_s=fixed.quantile(times,.95),http_mean_s=statistics.fmean(times),
                    sampled_whole_card_peak_mib=max(memory),phases=phases,
                    memory_window='200ms target whole-card sampling over formal replay client lifetime, including payload preparation; excludes startup, all four warmups and final flush',
                    timing_start=4,timing_end_exclusive=104,engine=launch['engine'],recipe=launch['recipe'],
                    effective_execution=effective,model_weights_sha256=launch['model_weights_sha256'],
                    service_sources_sha256=launch['sources_sha256'],fixed_binding=binding,bundle_binding=bundle_receipt,
                    source_directory=directory.relative_to(ROOT).as_posix())
                save(directory/'result.json',result);results.append(result);save(run/'completed.json',results)
                for name,expected in sources.items():assert digest(ROOT/'checks'/name)==expected
            finally:
                for process in (replay_process,sampler,child):fixed.stop_owned(process)
                if memory_stream is not None:memory_stream.close()
                save(directory/'cleanup.json',dict(completed_utc=utc(),service_pid=child.pid if child else None))
        a=next(row for row in results if row['mode']=='old_packed_mma')
        b=next(row for row in results if row['mode']=='groupmajor_dp4a_bn16')
        assert a['engine']==b['engine']
        assert a['effective_execution']['effective_engine_config']==b['effective_execution']['effective_engine_config']
        assert {k:v for k,v in a['recipe'].items() if k!='decode_arm'}=={k:v for k,v in b['recipe'].items() if k!='decode_arm'}
        assert [row['input_sha256'] for row in a['request_rows']]==[row['input_sha256'] for row in b['request_rows']]
        pairs=[dict(episode_id=x['episode_id'],step=x['step'],input_sha256=x['input_sha256'],
                    output_text_equal=x['output']==y['output'],output_token_ids_equal=x['output_token_ids']==y['output_token_ids'],
                    completion_count_equal=x['usage']['completion_tokens']==y['usage']['completion_tokens'],
                    finish_reason_equal=x['finish_reason']==y['finish_reason'],
                    actual_decode_forwards_equal=x['actual_decode_forwards']==y['actual_decode_forwards'],
                    old_http_s=x['http_s'],groupmajor_http_s=y['http_s']) for x,y in zip(a['request_rows'],b['request_rows'])]
        gate=all(all(row[key] for key in ('output_text_equal','output_token_ids_equal','completion_count_equal','finish_reason_equal','actual_decode_forwards_equal')) for row in pairs)
        comparison=dict(inputs_bytewise_identical=True,requests=100,pairs=pairs,output_equivalence_passed=gate,
            pure_kernel_speed_attribution_allowed=gate,
            p50_reduction_percent=100*(1-b['http_p50_s']/a['http_p50_s']),
            p95_reduction_percent=100*(1-b['http_p95_s']/a['http_p95_s']),
            mean_reduction_percent=100*(1-b['http_mean_s']/a['http_mean_s']),
            decode_with_logits_reduction_percent=100*(1-b['phases']['decode_with_logits_ms_per_actual_forward']/a['phases']['decode_with_logits_ms_per_actual_forward']))
        save(run/'result.json',dict(status='complete',algorithm=args.algorithm,sessions=results,comparison=comparison,
            completed_utc=utc(),scope='One frozen real model request per development100 case; natural generation, no SR/SPL or closed-loop quality claim'))
        save(run/'status.json',dict(status='complete',completed=2,output_equivalence_passed=gate,utc=utc()))
        print(json.dumps(dict(status='complete',output_equivalence_passed=gate,p50_reduction_percent=comparison['p50_reduction_percent'],p95_reduction_percent=comparison['p95_reduction_percent'])),flush=True)
    except BaseException as error:
        if created:
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
            save(run/'status.json',dict(status='failed',completed=len(results),utc=utc()))
        raise
    finally:
        for handle in reversed(locks):fcntl.flock(handle,fcntl.LOCK_UN);handle.close()


if __name__=='__main__':main()
