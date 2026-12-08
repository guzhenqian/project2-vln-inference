"""Serial GM baseline/cache replay of frozen consecutive real navigation histories.

Uses the archived replay client and its episode epochs. No SR/SPL, no mixing
with one-per-case100 replay. Default mode is CPU-only preflight.
"""
import argparse
import ast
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
from run_w4a8_decode_same100_20261204 import save,utc,stop,project,fixed_binding,audit_launch,augment_rows,BASE,LOCKS

PURE='serve_navigation_w4a8_decode_groupmajor_20261204.py'
SERVICES=dict(strictvision='serve_navigation_w4a8_gm_vision_strict_20261204.py',
              pixels='serve_navigation_w4a8_gm_cpu_pixels_20261204.py')


def declared_sources(service):
    tree=ast.parse((ROOT/'checks'/service).read_text())
    value=next(node.value for node in tree.body if isinstance(node,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='SOURCE_NAMES' for t in node.targets))
    def evaluate(node):
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):return evaluate(node.left)+evaluate(node.right)
        if isinstance(node,ast.Name) and node.id=='SOURCES':return list(SOURCES)
        if isinstance(node,ast.List):return [evaluate(e) for e in node.elts]
        if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
        if ast.unparse(node)=='Path(__file__).name':return service
        raise ValueError('Unsupported source declaration: '+ast.dump(node))
    return {name:digest(ROOT/'checks'/name) for name in evaluate(value)}


def bundle_binding(bundle,algorithm):
    manifest=read(bundle/'manifest.json');expected_count={'awq':96,'gptq':108}[algorithm]
    assert bundle==BASE/f'bundle_{algorithm}_v1'
    assert manifest['per_case_limit']==32 and len(manifest['episodes'])==4
    assert len(manifest['entries'])==expected_count and manifest['source_model_weights_sha256']==fixed.FROZEN[algorithm]
    counts=Counter(entry['episode_id'] for entry in manifest['entries'])
    assert set(counts)==set(manifest['episodes']) and all(1<=count<=32 for count in counts.values())
    assert [entry['episode_id'] for entry in manifest['entries']]==[eid for eid in manifest['episodes'] for _ in range(counts[eid])]
    for eid in manifest['episodes']:
        steps=[entry['step'] for entry in manifest['entries'] if entry['episode_id']==eid]
        assert steps==sorted(set(steps))
    source=project(manifest['source'])/'result.json'
    assert digest(source)==manifest['source_result_sha256']
    return manifest,dict(source=bundle.relative_to(ROOT).as_posix(),manifest_sha256=digest(bundle/'manifest.json'),
        original_result_sha256=manifest['source_result_sha256'],requests=expected_count,
        episodes=manifest['episodes'],requests_per_case=dict(counts),selection=manifest['selection'])


def warmup_cache_gate(service,kind):
    if kind=='strictvision':
        paths=[service/f'vision_cache_numeric_{i:04d}.json' for i in (0,1)]
        numeric=[read(path) for path in paths]
        assert all(row['passed'] and row['strict_bitwise_candidate'] for row in numeric)
        assert all(row['native_repeat_bitwise']['passed'] and row['copy_only_bitwise']['passed'] for row in numeric)
        gates=numeric[1]['partial_hit_gates']
        assert len(gates)==25
        assert {(row['mask'],row['distinct_misses']) for row in gates}=={(mask,n) for mask in ('prefix','suffix','even_odd') for n in range(1,9)}|{('all_hit_after_mixed_shapes',0)}
        assert all(row['strict_passed'] for row in gates)
    else:
        paths=[service/f'cpu_pixel_audit_{i:04d}.json' for i in (0,1)]
        for path in paths:
            row=read(path)
            assert row['passed'] and row['verify'] and row['scope']=='excluded_natural_input'
            assert all(image['bitwise_passed'] and image['actual_tensor_sha_performed'] for image in row['images'])
    return [dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path)) for path in paths]


def formal_cache_audit(service,kind,rows):
    receipts=[];resets=[];previous=None
    for row in rows:
        index=row['timing_index'];epoch='replay_case_'+row['episode_id']
        if kind=='strictvision':
            path=service/f'vision_cache_request_{index:04d}.json';value=read(path)
            assert value['request_index']==index and value['mode']=='cpu' and value['cache_capacity']==200
            assert value['completed_host_model_forward'] and value['numerical_gate']=='not_performed_for_this_request'
            assert json.loads(value['epoch'])==epoch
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
        previous=epoch
        receipts.append(dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),receipt=value))
    assert len(resets)==4
    return dict(kind=kind,excluded_numeric_sources=warmup_cache_gate(service,kind),case_resets=resets,formal_receipts=receipts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',choices=('awq','gptq'),required=True)
    parser.add_argument('--candidate-kind',choices=tuple(SERVICES),default='strictvision')
    parser.add_argument('--candidate-service')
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
    for name,expected in binding['service_source_sha256'].items():
        assert candidate_sources.get(name)==expected, 'Candidate changes frozen GM backbone: '+name
    sources=dict(binding['service_source_sha256']);sources.update(candidate_sources)
    for name in (Path(__file__).name,'run_w4a8_decode_same100_20261204.py','run_navigation_latency_study_20261120.py',
                 'replay_w4a8_same_payload_20261204.py','replay_w4a8_decode_same100_20261204.py',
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
            candidate_service=candidate,source_sha256=sources,fixed_binding=binding,bundle_binding=bundle_evidence,
            warmups='Two original natural shape smokes only, excluded indices0/1',timing_start=2,timing_end_exclusive=2+len(manifest['entries']),
            generation=dict(temperature=.3,top_p=.95,max_tokens=512,seed=7,natural_eos=True,return_token_ids=False),
            scope='Consecutive fixed real histories across four cases; per-case cache reset; no closed-loop actions or SR/SPL',
            token_observation='Archived client stores text and usage counts, not Token IDs; no retokenization or false token-ID equivalence claim'))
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
                command=[fixed.PYTHON,'-B','-u',str(ROOT/'checks/replay_w4a8_same_payload_20261204.py'),'replay',str(bundle),str(service),str(port),str(directory/'replay')]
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
                times=[row['http_s'] for row in rows]
                memory=[float(line.split(',')[1]) for line in (directory/'gpu_samples.csv').read_text().splitlines() if len(line.split(','))>=3]
                assert memory
                forwards=sum(row['actual_decode_forwards'] for row in rows)
                phase={name:dict(mean_ms=statistics.fmean(r[name] for r in rows),p50_ms=fixed.quantile([r[name] for r in rows],.5),p95_ms=fixed.quantile([r[name] for r in rows],.95))
                       for name in ('vision_ms','language_prefill_with_logits_ms','model_prefill_with_logits_ms','decode_with_logits_total_ms')}
                phase.update(actual_decode_forwards=forwards,decode_with_logits_ms_per_actual_forward=sum(row['decode_with_logits_total_ms'] for row in rows)/forwards)
                result=dict(status='complete',arm=arm,request_rows=rows,requests=len(rows),http_p50_s=statistics.median(times),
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
        assert a['engine']==b['engine'] and a['recipe']==b['recipe']
        assert a['effective_execution']['effective_engine_config']==b['effective_execution']['effective_engine_config']
        assert [row['input_sha256'] for row in a['request_rows']]==[row['input_sha256'] for row in b['request_rows']]
        pairs=[dict(episode_id=x['episode_id'],step=x['step'],input_sha256=x['input_sha256'],output_text_equal=x['output']==y['output'],
            usage_equal=x['usage']==y['usage'],finish_reason_equal=x['finish_reason']==y['finish_reason'],
            actual_decode_forwards_equal=x['actual_decode_forwards']==y['actual_decode_forwards'],baseline_http_s=x['http_s'],candidate_http_s=y['http_s'])
            for x,y in zip(a['request_rows'],b['request_rows'])]
        passed=all(all(row[key] for key in ('output_text_equal','usage_equal','finish_reason_equal','actual_decode_forwards_equal')) for row in pairs)
        comparison=dict(inputs_bytewise_identical=True,requests=len(pairs),pairs=pairs,output_equivalence_passed=passed,
            actual_token_ids_observed=False,p50_reduction_percent=100*(1-b['http_p50_s']/a['http_p50_s']),
            p95_reduction_percent=100*(1-b['http_p95_s']/a['http_p95_s']),mean_reduction_percent=100*(1-b['http_mean_s']/a['http_mean_s']))
        save(run/'result.json',dict(status='complete',algorithm=args.algorithm,candidate_kind=args.candidate_kind,sessions=results,comparison=comparison,
            completed_utc=utc(),scope='Identical consecutive real image histories; output text/usage/actual forwards compared; no SR/SPL and no false Token-ID equivalence claim'))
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
