"""Single-GPU W4A4 pilot, exclusively the four registered navigation episodes."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import traceback

import run_navigation_precision_newsystem_20261201 as system
import run_navigation_w4a16_latency_20261205 as process
import run_navigation_w4a8_opt_navigation_20261130 as old
from navigation_stage2_common import ROOT, digest, read
from navigation_repair_output_gate import inspect_answer
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop
from serve_navigation_w4a4_pilot_20261206 import RUN, ARMS, files, legacy_binding


def roster():
    from summarize_w4a8_winner100_20261205 import POLICY_FIELDS
    main=read(ROOT/'data/baseline/navigation_repair_20261112/original100.json')
    subset=read(ROOT/'data/baseline/navigation_repair_20261112/subset20.json')
    ids=subset['episodes'][:4]
    tracks=subset['trajectory_ids'][:4]
    lookup=dict(zip(main['episodes'],main['trajectory_ids'],strict=True))
    assert ids==['558','1164','591','1724'] and tracks==[lookup[i] for i in ids]
    assert all(main[k]==subset[k] for k in POLICY_FIELDS)
    return dict(main,episodes=ids,trajectory_ids=tracks,scope='W4A4 same four development cases, all outcomes retained')


def window(directory,group,arm,manifest,binding,sources,port):
    service=directory/'service'
    service.mkdir(parents=True)
    model='navigation-repair-'+group
    smokes=[dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in (0,1)]
    save(service/'request_plan.json',smokes)
    case_path=directory/'case_manifest.json'
    save(case_path,dict(manifest,model=model,dtype='W4A4'))
    old.navigation.verify_manifest(case_path)
    fixed=old.fixed
    env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_') and k not in ('CUDA_VISIBLE_DEVICES','DISPLAY')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1',PATH='/usr/lib/wsl/lib:'+env['PATH'])
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',port))
    command=[process.PYTHON,'-B','-u','checks/serve_navigation_w4a4_pilot_20261206.py','--group',group,
             '--arm',arm,'--run-dir',str(service),'--port',str(port)]
    server=evaluator=None
    started=system.utc()
    try:
        server=process.launch_proc(command,directory,env,'service')
        deadline=time.monotonic()+1200
        while True:
            assert server.poll() is None, 'Service exited during startup'
            try:
                with fixed.OPENER.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as reply:
                    assert json.load(reply)['data'][0]['id']==model
                break
            except OSError:
                assert time.monotonic()<deadline, 'Service startup timeout'
                time.sleep(2)
        launch,effective,_=system.execution_gate(service,binding,sources)
        payloads={i:json.loads(fixed.prepare_input(1.,i,'navigation')[-1]) for i in (0,1)}
        warmups=[]
        for i,spec in enumerate(smokes):
            row=fixed.request(port,model,spec,payloads,'nonstream',0.)
            gate=inspect_answer(row['response'])
            save(directory/f'natural_output_gate_{i}.json',gate)
            assert gate['passed']
            warmups.append(row)
        save(directory/'input_warmups.json',warmups)
        for length in (701,2815):
            observed=read(service/f'input_{length}.json')
            assert {k:observed[k] for k in ('input_ids','pixel_values')}==binding['original_smoke_input_tensors'][str(length)]
        folder=directory/'navigation'
        cmd=['bash','scripts/run_habitat_task_python.sh','-u','checks/run_navigation_vision_evaluator_20261204.py',
             '--policy','memory','--manifest',str(case_path),'--output',str(folder),'--endpoint',f'http://127.0.0.1:{port}/v1',
             '--cache-service-dir',str(service)]
        evaluator=process.launch_proc(cmd,directory,env,'navigation')
        while evaluator.poll() is None:
            assert server.poll() is None, 'Service exited during evaluation'
            assert time.time()-(directory/'navigation_console.log').stat().st_mtime<1200,'Evaluator stalled'
            time.sleep(3)
        assert evaluator.returncode==0
        save(directory/'tail_request.json',fixed.request(port,model,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.))
        result=old.audit_navigation(folder,service,first_index=2)
        for i,row in enumerate(warmups):
            old.inspect_timing(service,i,row['usage'])
        system.execution_gate(service,binding,sources)
        assert result['status']=='complete' and result['case_count']==4 and not result['infrastructure_errors'] and not result['warmup_errors']
        assert {(e['episode_id'],e['trajectory_id']) for e in result['episodes']}==set(zip(manifest['episodes'],manifest['trajectory_ids']))
        result.update(group=group,arm=arm,started_utc=started,completed_utc=system.utc(),model_weights_sha256=launch['model_weights_sha256'],
            recipe=launch['recipe'],effective_engine=effective['effective_engine_config'],source_sha256=sources,
            timing_navigation_first_actual_request=4,gpu_samples_sha256=digest(folder/'gpu_samples.csv'),
            trajectory_evidence=old.navigation.trajectory_evidence(folder,manifest['episodes']))
        save(directory/'result.json',result)
        return result
    finally:
        process.end_owned(evaluator)
        process.end_owned(server)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms',choices=ARMS,nargs='+',required=True)
    p.add_argument('--models',choices=('awq','gptq'),nargs='+',default=('awq','gptq'))
    p.add_argument('--revision',type=int,default=1)
    args=p.parse_args()
    assert len(set(args.arms))==len(args.arms) and args.revision>0
    signal.signal(signal.SIGTERM,stop)
    manifest=roster()
    with ExitStack() as locks:
        for name in LOCKS:
            f=locks.enter_context((ROOT/name).open('a+'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in args.arms:
            for model in args.models:
                group=model+'_w4a4'
                dest=RUN/f'{arm}_{model}_v{args.revision}'
                binding=legacy_binding(group)
                sources,extras=files(binding,arm)
                prot=dict(group=group,arm=arm,manifest=manifest,controller_sha256=digest(Path(__file__)),weights=binding['model_weights_sha256'],
                          sources=sources,extra_sources=extras,revision=args.revision)
                if (dest/'protocol.json').exists():
                    assert prot==read(dest/'protocol.json'), 'Source revision mismatch'
                else:
                    save(dest/'protocol.json',prot)
                if (dest/'accepted.json').exists():
                    rec=read(dest/'accepted.json')
                    assert (ROOT/rec['source']).is_relative_to(dest) and digest(ROOT/rec['source'])==rec['sha256']
                    continue
                occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
                assert not occupied,occupied
                assert shutil.disk_usage(ROOT).free>2*1024**3
                num=1+max((int(d.name[7:]) for d in dest.glob('attempt[0-9]*')),default=0)
                attempt=dest/f'attempt{num:02d}'
                state=dict(status='running',pid=os.getpid(),started_utc=system.utc(),arm=arm,model=model,attempt=system.rel(attempt))
                save(RUN/'status.json',state)
                print('START',model,arm,system.utc(),flush=True)
                try:
                    result=window(attempt,group,arm,manifest,binding,sources,27800+32*num+int(model=='gptq'))
                    assert files(binding,arm)==(sources,extras)
                    path=attempt/'result.json'
                    save(dest/'accepted.json',dict(source=system.rel(path),sha256=digest(path),protocol_sha256=digest(dest/'protocol.json')))
                    print('ACCEPTED',model,arm,result['actual_model_calls'],result['success_count'],flush=True)
                except BaseException as exc:
                    state.update(status='interrupted',error=repr(exc),traceback=traceback.format_exc())
                    save(attempt/'failure.json',state)
                    save(RUN/'status.json',state)
                    raise
        save(RUN/'status.json',dict(status='queue_complete',arms=args.arms,ended_utc=system.utc()))


if __name__=='__main__':
    main()
