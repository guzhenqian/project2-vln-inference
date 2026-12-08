"""Serial FP16+DART 75% paired validation of the frozen four-case latency winner."""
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

from run_navigation_fp16_dart75_opt_20261207 import (
    ROOT, ENTRY, EVALUATOR, REFERENCE, ROSTER, check_engine, requests_and_traces,
    verify_manifest, launch_proc, PYTHON, OPENER, prepare_input, request, utc, inspect_answer,
    audit_navigation, inspect_timing, trajectory_evidence, end_owned, LOCKS, save, stop,
    read, digest, rel, source,
)
from serve_navigation_fp16_dart75_opt_20261207 import RUN as PILOT, files
from summarize_navigation_fp16_dart75_opt_20261207 import POLICY_FIELDS, window as audit_pilot

RUN = PILOT/'same100_v1'
ARMS = ('baseline','combined')


from datetime import datetime, timezone
from run_fp16_dart75_same100_20261207 import registered, share_frames

def check_pairs(raw, ids, trajectories):
    planned = dict(zip(ids, trajectories, strict=True))
    executed = [(e['episode_id'], e['trajectory_id']) for e in raw['episodes']]
    assert len(executed) == len(planned) == len(ids) and dict(executed) == planned


def finish_window(directory, arm, spec, sources, started):
    service, nav = directory/'service', directory/'navigation'
    manifest = spec['manifest']
    assert read(directory/'case_manifest.json') == read(nav/'manifest.json') == manifest
    warmups = read(directory/'input_warmups.json')
    assert len(warmups) == 2 and read(directory/'tail_request.json')['spec']['phase'] == 'flush'
    for i,n in enumerate((701,2815)):
        observed, reference = read(service/f'input_{n}.json'), read(REFERENCE/f'input_{n}.json')
        assert observed['request_index'] == i and all(observed[k]==reference[k] for k in ('input_ids','pixel_values'))
        assert read(directory/f'natural_output_gate_{i}.json')['passed']
    assert all(digest(service/'source_snapshot'/k)==v for k,v in sources.items())
    launch,effective = check_engine(service,arm,spec,sources)
    raw=audit_navigation(nav,service,first_index=2)
    for i,row in enumerate(warmups):
        inspect_timing(service,i,row['usage'])
    assert raw['status']=='complete' and raw['case_count']==len(manifest['episodes']) and not raw['infrastructure_errors'] and not raw['warmup_errors']
    check_pairs(raw, manifest['episodes'], manifest['trajectory_ids'])
    traces=requests_and_traces(service,nav,raw)
    proof=directory/'dart_route_audit.json'
    save(proof,dict(verified=True,verified_requests=len(traces),requests=traces))
    check_engine(service,arm,spec,sources)
    raw.update(group='fp16_dart75',arm=arm,started_utc=started,completed_utc=datetime.fromtimestamp((directory/'tail_request.json').stat().st_mtime, timezone.utc).isoformat(), postprocessed_utc=utc(),model_weights_sha256=launch['model_weights_sha256'],
               recipe=launch['recipe'],effective_engine=effective['effective_engine_config'],source_sha256=sources,
               timing_navigation_first_actual_request=4,memory_sampling_target_ms=200,memory_scope=spec['memory'],
               gpu_samples_sha256=digest(nav/'gpu_samples.csv'),dart_route_evidence=source(proof),
               trajectory_evidence=trajectory_evidence(nav,manifest['episodes']))
    save(directory/'result.json',raw)
    return raw


def window(directory, arm, spec, sources):
    service=directory/'service'
    service.mkdir(parents=True)
    smokes=[dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in (0,1)]
    save(service/'request_plan.json',smokes)
    manifest=spec['manifest']
    model=manifest['model']
    manifest_path=directory/'case_manifest.json'
    save(manifest_path,manifest)
    verify_manifest(manifest_path)
    env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_') and k not in ('CUDA_VISIBLE_DEVICES','DISPLAY')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1',PATH='/usr/lib/wsl/lib:'+env['PATH'])
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0))
        port=probe.getsockname()[1]
    started=utc()
    server=evaluator=None
    try:
        server=launch_proc([PYTHON,'-B','-u',ENTRY,'--arm',arm,'--run-dir',str(service),'--port',str(port)],directory,env,'service')
        deadline=time.monotonic()+1200
        while True:
            assert server.poll() is None, 'Service exited during startup, inspect service_console.log'
            try:
                with OPENER.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as reply:
                    assert json.load(reply)['data'][0]['id']==model
                break
            except OSError:
                assert time.monotonic()<deadline, 'Service startup timed out'
                time.sleep(2)
        launch,effective=check_engine(service,arm,spec,sources)
        payloads={i:json.loads(prepare_input(1.,i,'navigation')[-1]) for i in (0,1)}
        warmups=[]
        for i,smoke in enumerate(smokes):
            row=request(port,model,smoke,payloads,'nonstream',0.)
            gate=inspect_answer(row['response'])
            save(directory/f'natural_output_gate_{i}.json',gate)
            assert gate['passed']
            warmups.append(row)
        save(directory/'input_warmups.json',warmups)
        for i,n in enumerate((701,2815)):
            got=read(service/f'input_{n}.json')
            ref=read(REFERENCE/f'input_{n}.json')
            assert got['request_index']==i and all(got[k]==ref[k] for k in ('input_ids','pixel_values'))
        nav=directory/'navigation'
        evaluator=launch_proc(['bash','scripts/run_habitat_task_python.sh','-u',EVALUATOR,'--policy','memory',
                               '--manifest',str(manifest_path),'--output',str(nav),'--endpoint',f'http://127.0.0.1:{port}/v1',
                               '--cache-service-dir',str(service)],directory,env,'navigation')
        while evaluator.poll() is None:
            assert server.poll() is None and time.time()-(directory/'navigation_console.log').stat().st_mtime<1200
            time.sleep(3)
        assert evaluator.returncode==0, 'Navigation process failed, inspect navigation_console.log'
        save(directory/'tail_request.json',request(port,model,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.))
        return finish_window(directory,arm,spec,sources,started)
    finally:
        end_owned(evaluator)
        end_owned(server)



def run():
    RUN.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        for lock in LOCKS:
            h=stack.enter_context((ROOT/lock).open('a+'))
            fcntl.flock(h,fcntl.LOCK_EX)
        protocol,common,tracks=registered()
        signature=digest(RUN/'protocol.json')
        supplement=RUN/'audit_order_v2.json'
        change=dict(protocol=signature, runner=source(Path(__file__).resolve()), reason='Habitat executes in scene order. Validate unique episode/trajectory pairs and join timings in actual execution order.')
        if supplement.exists():
            assert read(supplement)==change
        else:
            save(supplement,change)
        images={}
        for n,ids in enumerate(protocol['new_windows'],1):
            order=ARMS if n%2 else ARMS[::-1]
            for arm in order:
                base=RUN/f'chunk{n:02d}'/arm
                acc=base/'accepted.json'
                if acc.exists():
                    ref=read(acc)
                    path=(ROOT/ref['source']).resolve()
                    assert path.is_relative_to(base) and digest(path)==ref['sha256'] and ref['protocol']==signature
                    raw=read(path)
                else:
                    batch=dict(common['manifest'],episodes=ids,trajectory_ids=[tracks[i] for i in ids],
                               scope='Original100 continuation: FP16+DART75 paired block',
                               selection='Frozen original100 order, excluding only the four reused screening cases')
                    sources=protocol['arm_sources'][arm]
                    assert sources==files(arm)
                    while subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
                        save(RUN/'status.json',dict(status='waiting_for_gpu',chunk=n,arm=arm))
                        time.sleep(15)
                    number=1+max((int(x.name[7:]) for x in base.glob('attempt[0-9]*')),default=0)
                    folder=base/f'attempt{number:02d}'
                    original_attempt=base/'attempt01'
                    recover=n==1 and arm=='baseline' and (original_attempt/'failure.json').is_file()
                    if recover:
                        failure=read(original_attempt/'failure.json')
                        assert "for e in raw['episodes']]==list(zip(manifest" in failure['traceback'] and failure['error']=='AssertionError()'
                        folder=original_attempt
                    state=dict(status='running',arm=arm,chunk=n,pid=os.getpid(),attempt=rel(folder),started_utc=utc())
                    save(RUN/'status.json',state)
                    print('START',n,arm,ids,state['started_utc'],flush=True)
                    try:
                        assert shutil.disk_usage(ROOT).free>1024**3,'Insufficient free disk for next block'
                        if recover:
                            raw=finish_window(folder,arm,dict(common,manifest=batch),sources,failure['started_utc'])
                            save(folder/'recovery.json',dict(failure=source(folder/'failure.json'), amendment=source(supplement), completed=utc()))
                        else:
                            raw=window(folder,arm,dict(common,manifest=batch),sources)
                        assert files(arm)==sources
                        path=folder/'result.json'
                        save(acc,dict(source=rel(path),sha256=digest(path),protocol=signature,amendment=digest(supplement)))
                    except BaseException as exc:
                        state.update(status='interrupted',error=repr(exc),traceback=traceback.format_exc())
                        folder.mkdir(parents=True,exist_ok=True)
                        save(folder/('recovery_failure.json' if recover else 'failure.json'),state)
                        save(RUN/'status.json',state)
                        raise
                assert raw['arm']==arm
                check_pairs(raw,ids,[tracks[i] for i in ids])
                share_frames(path.parent/'navigation',images)
                print('ACCEPTED',n,arm,raw['success_count'],raw['request_median_s'],flush=True)
        save(RUN/'status.json',dict(status='gpu_complete',arms=ARMS,ended_utc=utc()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    run()
