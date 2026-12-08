"""Owned serial services for identical real-history CPU-cache replay.

Replay is an isolated experiment; it never claims closed-loop SR/SPL. Natural
outputs and lengths are compared explicitly before interpreting any speedup.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import statistics
import subprocess
import time
import traceback

import run_navigation_w4a8_opt_navigation_20261130 as old
from navigation_stage2_common import ROOT,read,digest
from run_navigation_w4a8_vision_baseline_20261204 import save,stop,BASE,LOCKS
import serve_navigation_vision_cache_20261204 as service_module


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm',choices=['awq','gptq'],required=True)
    p.add_argument('--bundle',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--modes',nargs='+',choices=['off','cpu'],default=['off','cpu'])
    p.add_argument('--port',type=int,default=25140)
    p.add_argument('--startup-timeout',type=int,default=1200)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    run=old.project_path(args.output); bundle=old.project_path(args.bundle)
    assert run.is_relative_to(BASE) and not run.exists()
    manifest=read(bundle/'manifest.json')
    sources={n:digest(ROOT/'checks'/n) for n in service_module.SOURCE_NAMES}
    selection=ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
    payloads={s:json.loads(old.fixed.prepare_input(1.,s,'navigation')[-1]) for s in (0,1)}
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',requests=len(manifest['entries']),gpu_started=False),ensure_ascii=False));return
    locks=[];results=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+');locks.append(h);fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute: '+compute
        run.mkdir(parents=True)
        snapshot=dict(sources)
        for name in ('run_w4a8_same_payload_20261204.py','replay_w4a8_same_payload_20261204.py',
                     'run_navigation_w4a8_vision_baseline_20261204.py','run_navigation_w4a8_opt_navigation_20261130.py'):
            snapshot[name]=digest(ROOT/'checks'/name)
        for name,sha in snapshot.items():
            dest=run/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/'checks'/name,dest);assert digest(dest)==sha
        save(run/'protocol.json',dict(created_utc=old.utc(),algorithm=args.algorithm,modes=args.modes,
            bundle=bundle.relative_to(ROOT).as_posix(),bundle_sha256=digest(bundle/'manifest.json'),source_sha256=sources,
            client_sha256=digest(ROOT/'checks/replay_w4a8_same_payload_20261204.py'),
            controller_sha256=digest(Path(__file__)),selection_sha256=digest(selection),
            scope='Identical real navigation payloads replayed with natural sampling; no actions fed back, no navigation SR/SPL.',
            output_gate='All outputs and completion counts reported; changed output lengths disallow pure cache speed attribution'))
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),locks=list(LOCKS)))
        signal.signal(signal.SIGTERM,stop)
        for mode in args.modes:
            save(run/'status.json',dict(status='running',current=mode,completed=len(results),utc=old.utc()))
            directory=run/mode; service=directory/'service';service.mkdir(parents=True)
            save(service/'request_plan.json',[dict(phase='input_warmup',sample=s,tokens=0,repeat=0) for s in (0,1)])
            command=[old.fixed.PYTHON,'-B','-u',str(ROOT/'checks/serve_navigation_vision_cache_20261204.py'),
                '--algorithm',args.algorithm,'--vision-cache',mode,'--selection',str(selection),'--run-dir',str(service),'--port',str(args.port)]
            env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_')}
            env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1')
            env['PATH']='/usr/lib/wsl/lib:'+env.get('PATH','');env.pop('DISPLAY',None);env.pop('CUDA_VISIBLE_DEVICES',None)
            child=sampler=client=None; memory_stream=None
            try:
                with socket.socket() as probe:probe.bind(('127.0.0.1',args.port))
                with (directory/'service_console.log').open('x') as console:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
                save(directory/'ownership.json',dict(service_pid=child.pid,service_process_group=child.pid,port=args.port,argv=command))
                deadline=time.monotonic()+args.startup_timeout
                model='navigation-repair-'+args.algorithm+'_w4a8'
                while True:
                    assert child.poll() is None,'Service exited during startup'
                    try:
                        with old.fixed.OPENER.open(f'http://127.0.0.1:{args.port}/v1/models',timeout=3) as response:
                            assert json.load(response)['data'][0]['id']==model
                        break
                    except OSError:
                        assert time.monotonic()<deadline,'Startup timeout';time.sleep(2)
                launch=read(service/'launch.json');assert launch['sources_sha256']==sources
                assert launch['model_weights_sha256']==manifest['source_model_weights_sha256']
                effective=read(service/'effective_inprocess_engine.json')
                assert effective['effective_engine_config']['distributed_executor_backend']=='uni'
                assert effective['effective_engine_config']['prefill_interval']==2
                assert read(service/'startup_graph_capture.json')['actual_capture_observed']
                smokes=[]
                for s in (0,1):
                    row=old.fixed.request(args.port,model,dict(phase='input_warmup',sample=s,tokens=0,repeat=0),payloads,'nonstream',0.)
                    gate=old.inspect_answer(row['response']);save(directory/f'natural_output_gate_{s}.json',gate)
                    assert gate['passed'],'Malformed natural smoke'
                    smokes.append(row);save(directory/'input_warmups.json',smokes)
                if mode=='cpu':
                    assert all(read(service/f'vision_cache_numeric_{s:04d}.json')['passed'] for s in (0,1))
                memory_stream=(directory/'gpu_samples.csv').open('x')
                sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],
                    stdout=memory_stream,stderr=subprocess.DEVNULL,start_new_session=True)
                client_command=[old.fixed.PYTHON,'-B','-u',str(ROOT/'checks/replay_w4a8_same_payload_20261204.py'),
                    'replay',str(bundle),str(service),str(args.port),str(directory/'replay')]
                with (directory/'client_console.log').open('x') as console:
                    client=subprocess.Popen(client_command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
                save(directory/'client_ownership.json',dict(pid=client.pid,process_group=client.pid,argv=client_command))
                while client.poll() is None:
                    assert child.poll() is None,'Service died during replay';time.sleep(1)
                assert client.returncode==0,'Replay client failed'
                old.fixed.stop_owned(sampler);sampler=None;memory_stream.close();memory_stream=None
                tail=old.fixed.request(args.port,model,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.)
                save(directory/'tail_request.json',tail)
                rows=[json.loads(line) for line in (directory/'replay/requests.jsonl').read_text(encoding='utf-8').splitlines()]
                assert len(rows)==len(manifest['entries'])
                for i,row in enumerate(rows,2):
                    old.inspect_timing(service,i,row['usage'])
                    row.update(timing_index=i,timing_source=(service/f'timing_{i:03d}.json').relative_to(ROOT).as_posix(),
                               timing_sha256=digest(service/f'timing_{i:03d}.json'))
                    if mode=='cpu':
                        receipt_path=service/f'vision_cache_request_{i:04d}.json'
                        receipt=read(receipt_path)
                        assert receipt['mode']=='cpu' and receipt['request_index']==i and receipt['cache_capacity']==200
                        assert receipt['numerical_gate']=='not_performed_for_this_request'
                        assert json.loads(receipt['epoch'])=='replay_case_'+row['episode_id']
                        row.update(cache_receipt_source=receipt_path.relative_to(ROOT).as_posix(),cache_receipt_sha256=digest(receipt_path))
                times=[r['http_s'] for r in rows]
                memory=[float(line.split(',')[1]) for line in (directory/'gpu_samples.csv').read_text().splitlines() if len(line.split(','))>=3]
                result=dict(status='complete',mode=mode,requests=len(rows),request_rows=rows,
                    http_p50_s=statistics.median(times),http_p95_s=old.fixed.quantile(times,.95),http_mean_s=statistics.fmean(times),
                    completion_tokens=sum(r['usage']['completion_tokens'] for r in rows),
                    sampled_whole_card_peak_mib=max(memory),memory_window='Client lifetime including payload preparation, excluded service startup/shape gates/final flush',
                    engine=launch['engine'],recipe=launch['recipe'],effective_execution=effective,
                    model_weights_sha256=launch['model_weights_sha256'],source_sha256=sources)
                save(directory/'result.json',result);results.append(result);save(run/'completed.json',results)
                for n,sha in sources.items():assert digest(ROOT/'checks'/n)==sha
            finally:
                for process in (client,sampler,child):old.fixed.stop_owned(process)
                if memory_stream is not None:memory_stream.close()
                save(directory/'cleanup.json',dict(completed_utc=old.utc(),service_pid=child.pid if child else None))
        comparisons=[]
        if len(results)==2:
            a=next(r for r in results if r['mode']=='off');b=next(r for r in results if r['mode']=='cpu')
            assert a['engine']==b['engine'] and a['recipe']==b['recipe']
            assert a['effective_execution']['effective_engine_config']==b['effective_execution']['effective_engine_config']
            assert [r['input_sha256'] for r in a['request_rows']]==[r['input_sha256'] for r in b['request_rows']]
            comparisons.append(dict(inputs_bytewise_identical=True,requests=a['requests'],
                output_equal=sum(x['output']==y['output'] for x,y in zip(a['request_rows'],b['request_rows'])),
                completion_count_equal=sum(x['usage']['completion_tokens']==y['usage']['completion_tokens'] for x,y in zip(a['request_rows'],b['request_rows'])),
                p50_reduction_percent=100*(1-b['http_p50_s']/a['http_p50_s']),p95_reduction_percent=100*(1-b['http_p95_s']/a['http_p95_s'])))
        save(run/'result.json',dict(status='complete',sessions=results,comparisons=comparisons,completed_utc=old.utc()))
        save(run/'status.json',dict(status='complete',completed=len(results),utc=old.utc()))
        print(json.dumps(dict(status='complete',comparisons=comparisons),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(results),utc=old.utc()))
        raise
    finally:
        for h in reversed(locks):fcntl.flock(h,fcntl.LOCK_UN);h.close()


if __name__=='__main__':main()
