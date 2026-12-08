"""Serial W8A8 four-case screen, then fresh baseline and frozen winner on original100."""
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import traceback

from navigation_stage2_common import ROOT, read, digest
from navigation_repair_output_gate import inspect_answer
import run_navigation_w4a4_pilot_20261206 as pilot
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop
from serve_navigation_w8a8_20261207 import RUN, ARMS, VISUAL, ENGINE, binding_for, files
from summarize_w4a8_winner100_20261205 import POLICY_FIELDS, rel, source

ENTRY='checks/serve_navigation_w8a8_20261207.py'
EVALUATOR='checks/run_navigation_vision_evaluator_20261204.py'
ROSTER=ROOT/'data/baseline/navigation_repair_20261112/original100.json'
MODELS=('awq','gptq')


def execution(service,binding,sources,arm):
    launch=read(service/'launch.json')
    effective=read(service/'effective_inprocess_engine.json')
    cfg=effective['effective_engine_config']
    assert launch['recipe']==binding['recipe'] and launch['sources_sha256']==sources and launch['variant']==arm
    assert launch['model_weights_sha256']==binding['model_weights_sha256'] and launch['recipe']['activation_bits']==launch['recipe']['weight_bits']==8
    assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor') and effective['model_class'].endswith('.W8A8Model')
    assert cfg['enable_mp_engine'] is False and all(cfg[k]==v for k,v in ENGINE.items())
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    proof=read(service/'execution_audit.json')['native_awq_receipt']
    assert proof['verified'] and proof['loaded_quantized_tensor_count']==756 and proof['module_count']==144
    install=read(service/'w8a8_install.json')
    assert install['arm']==arm and install['modules']==144 and len(install['geometries'])==4
    return launch,effective,install


def run_window(directory,model,arm,manifest,binding,sources):
    group = model+'_w8a8'
    model_id = 'navigation-repair-'+group
    service = directory/'service'
    service.mkdir(parents=True)
    smokes = [dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in (0,1)]
    save(service/'request_plan.json',smokes)
    case_file = directory/'case_manifest.json'
    save(case_file,dict(manifest,model=model_id,dtype='W8A8'))
    pilot.old.navigation.verify_manifest(case_file)
    env = {k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_') and k not in ('CUDA_VISIBLE_DEVICES','DISPLAY')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1',PATH='/usr/lib/wsl/lib:'+env['PATH'])
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0))
        port = probe.getsockname()[1]
    fixed = pilot.old.fixed
    cmd = [pilot.process.PYTHON,'-B','-u',ENTRY,'--group',group,'--arm',arm,'--run-dir',str(service),'--port',str(port)]
    started = pilot.system.utc()
    server = evaluator = None
    try:
        server = pilot.process.launch_proc(cmd,directory,env,'service')
        deadline = time.monotonic()+1200
        while True:
            assert server.poll() is None, 'Service exited during startup'
            try:
                with fixed.OPENER.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as reply:
                    assert json.load(reply)['data'][0]['id']==model_id
                break
            except OSError:
                assert time.monotonic()<deadline, 'Service startup timeout'
                time.sleep(2)
        launch,effective,_ = execution(service,binding,sources,arm)
        payloads = {i:json.loads(fixed.prepare_input(1.,i,'navigation')[-1]) for i in (0,1)}
        warmups = []
        for i,spec in enumerate(smokes):
            row = fixed.request(port,model_id,spec,payloads,'nonstream',0.)
            gate = inspect_answer(row['response'])
            save(directory/f'natural_output_gate_{i}.json',gate)
            assert gate['passed']
            warmups.append(row)
        save(directory/'input_warmups.json',warmups)
        for length in (701,2815):
            observed = read(service/f'input_{length}.json')
            assert {k:observed[k] for k in ('input_ids','pixel_values')}==binding['original_smoke_input_tensors'][str(length)]
        folder = directory/'navigation'
        cmd = ['bash','scripts/run_habitat_task_python.sh','-u',EVALUATOR,'--policy','memory','--manifest',str(case_file),
               '--output',str(folder),'--endpoint',f'http://127.0.0.1:{port}/v1','--cache-service-dir',str(service)]
        evaluator = pilot.process.launch_proc(cmd,directory,env,'navigation')
        while evaluator.poll() is None:
            assert server.poll() is None, 'Service exited during navigation'
            assert time.time()-(directory/'navigation_console.log').stat().st_mtime < 1200, 'Evaluator stalled'
            time.sleep(3)
        assert evaluator.returncode==0, 'Navigation process exited with error'
        save(directory/'tail_request.json',fixed.request(port,model_id,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.))
        raw = pilot.old.audit_navigation(folder,service,first_index=2)
        for i,row in enumerate(warmups):
            pilot.old.inspect_timing(service,i,row['usage'])
        execution(service,binding,sources,arm)
        assert raw['status']=='complete' and raw['case_count']==len(manifest['episodes'])
        assert not raw['infrastructure_errors'] and not raw['warmup_errors']
        assert {(e['episode_id'],e['trajectory_id']) for e in raw['episodes']}==set(zip(manifest['episodes'],manifest['trajectory_ids']))
        raw.update(group=group,arm=arm,started_utc=started,completed_utc=pilot.system.utc(),
            model_weights_sha256=launch['model_weights_sha256'],recipe=launch['recipe'],effective_engine=effective['effective_engine_config'],
            source_sha256=sources,timing_navigation_first_actual_request=4,
            gpu_samples_sha256=digest(folder/'gpu_samples.csv'),trajectory_evidence=pilot.old.navigation.trajectory_evidence(folder,manifest['episodes']))
        save(directory/'result.json',raw)
        return raw
    finally:
        pilot.process.end_owned(evaluator)
        pilot.process.end_owned(server)


def manifests():
    full=read(ROSTER)
    four=pilot.roster()
    lookup=dict(zip(full['episodes'],full['trajectory_ids'],strict=True))
    assert len(lookup)==len(full['episodes'])==100 and all(full[k]==four[k] for k in POLICY_FIELDS)
    assert all(lookup[e]==t for e,t in zip(four['episodes'],four['trajectory_ids'],strict=True))
    rest=[e for e in full['episodes'] if e not in four['episodes']]
    def subset(ids):
        return dict(full,episodes=ids,trajectory_ids=[lookup[e] for e in ids],scope='W8A8 same development cases',
                    selection='Four fixed screening episodes and original100 complement in frozen order')
    return subset(four['episodes']),[subset(rest[i:i+16]) for i in range(0,len(rest),16)]


def compact_frames(nav,index):
    # The simulator still saves every original PNG. Share identical new-study file bytes
    # only after measured requests and all evaluator activity have finished.
    for path in nav.glob('episode_*/*.png'):
        key=(path.parent.name,path.name,path.stat().st_size)
        by_hash=index.setdefault(key,{})
        checksum=digest(path)
        other=by_hash.setdefault(checksum,path)
        if other!=path and not path.samefile(other):
            tmp=path.with_suffix('.link')
            os.link(other,tmp)
            os.replace(tmp,path)


def run():
    four,chunks=manifests()
    bounds={m:binding_for(m) for m in MODELS}
    sources={m:{a:files(bounds[m],a) for a in ARMS} for m in MODELS}
    spec=dict(roster=source(ROSTER),four=four['episodes'],windows=[m['episodes'] for m in chunks],
              weights={m:b['model_weights_sha256'] for m,b in bounds.items()},sources=sources,
              timings='All actual HTTP requests pooled; 200ms whole-card peak, evaluator startup through exit',
              selection='Screen all five per checkpoint; require at least baseline successes and no more format errors, rank by P50 then P95; baseline eligible.',
              runtime=source(Path(__file__).resolve()),evaluator=source(ROOT/EVALUATOR))
    protocol=RUN/'protocol.json'
    if protocol.exists():
        assert spec==read(protocol),'Changed registration'
    else:
        save(protocol,spec)
    image_index={}
    def batch(model,arm,stage,manifest):
        dest=RUN/stage/model/arm
        accepted=dest/'accepted.json'
        if accepted.exists():
            rec=read(accepted)
            path=(ROOT/rec['source']).resolve()
            assert path.is_relative_to(dest) and digest(path)==rec['sha256'] and rec['protocol']==digest(protocol)
            raw=read(path)
        else:
            while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip():
                time.sleep(15)
            assert shutil.disk_usage(ROOT).free>2*2**30,'Not enough disk for next window'
            attempt=1+max((int(d.name[7:]) for d in dest.glob('attempt[0-9]*')),default=0)
            folder=dest/f'attempt{attempt:02d}'
            state=dict(status='running',model=model,arm=arm,stage=stage,attempt=rel(folder),pid=os.getpid(),started_utc=pilot.system.utc())
            save(RUN/'status.json',state)
            print('START',model,arm,stage,state['started_utc'],flush=True)
            try:
                assert sources[model][arm]==files(bounds[model],arm)
                raw=run_window(folder,model,arm,manifest,bounds[model],sources[model][arm])
                path=folder/'result.json'
                save(accepted,dict(source=rel(path),sha256=digest(path),protocol=digest(protocol)))
            except BaseException as exc:
                state.update(status='interrupted',error=repr(exc),traceback=traceback.format_exc())
                save(folder/'failure.json',state)
                save(RUN/'status.json',state)
                raise
        assert raw['arm']==arm and raw['group']==model+'_w8a8'
        assert {e['episode_id'] for e in raw['episodes']}==set(manifest['episodes'])
        compact_frames(path.parent/'navigation',image_index)
        print('ACCEPTED',stage,model,arm,raw['success_count'],raw['actual_model_calls'],raw['request_median_s'],flush=True)
        return raw
    pilots={m:{} for m in MODELS}
    for arm in ARMS:
        for m in MODELS:
            pilots[m][arm]=batch(m,arm,'pilot4',four)
    winners={}
    ranking={}
    for m,arms in pilots.items():
        base=arms['baseline']
        ranking[m]={a:dict(successes=r['success_count'],errors=r['error_count'],p50=r['request_median_s'],p95=r['request_p95_s'],
            spl=r['spl'],semantic_matches=sum(t['complete_semantic_trajectory_sha256']==base['trajectory_evidence'][e]['complete_semantic_trajectory_sha256'] for e,t in r['trajectory_evidence'].items()),
            result=read(RUN/'pilot4'/m/a/'accepted.json')) for a,r in arms.items()}
        eligible=[a for a,r in arms.items() if r['success_count']>=base['success_count'] and r['error_count']<=base['error_count']]
        winners[m]=min(eligible,key=lambda a:(arms[a]['request_median_s'],arms[a]['request_p95_s']))
    selection=dict(winners=winners,pilot=ranking,protocol_sha256=digest(protocol))
    if (RUN/'selection.json').exists():
        assert read(RUN/'selection.json')==selection
    else:
        save(RUN/'selection.json',selection)
    for i,manifest in enumerate(chunks,1):
        for m in MODELS:
            for a in dict.fromkeys(('baseline',winners[m])):
                batch(m,a,f'new96/chunk{i:02d}',manifest)
    save(RUN/'status.json',dict(status='gpu_complete',winners=winners,ended_utc=pilot.system.utc()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    RUN.mkdir(exist_ok=True,parents=True)
    with ExitStack() as locks:
        for name in LOCKS:
            handle=locks.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX)
        run()

