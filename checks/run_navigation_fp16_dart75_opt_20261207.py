"""FP16+DART75 comparison restricted to four preselected full navigation episodes."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import traceback

from audit_navigation_reuse_20261201 import EXPECTED_ENGINE
from navigation_stage2_common import ROOT, read, digest
from navigation_repair_output_gate import inspect_answer
from run_navigation_w4a4_pilot_20261206 import roster
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop
from run_navigation_w8a16_20261207 import compact_frames
from run_navigation_w4a16_latency_20261205 import end_owned, launch_proc
from run_navigation_latency_navigation_20261120 import trajectory_evidence, verify_manifest
from run_navigation_latency_study_20261120 import OPENER, PYTHON, prepare_input, request, utc
from run_navigation_repair_checked import audit_navigation, inspect_timing
from summarize_w4a8_winner100_20261205 import rel, source

ENTRY = 'checks/serve_navigation_fp16_dart75_opt_20261207.py'
EVALUATOR = 'checks/run_navigation_vision_evaluator_20261204.py'
REFERENCE = ROOT/'logs/navigation_latency_20261120/navigation_native2_v1/02_fp16_inprocess2/service'
ROSTER = ROOT/'data/baseline/navigation_repair_20261112/original100.json'
QUARTET = ROOT/'data/baseline/navigation_repair_20261112/subset20.json'


def register(run, arms, model_id):
    reference = read(REFERENCE/'launch.json')
    manifest = dict(roster(), model=model_id, dtype='FP16', token_method='dart', token_keep_ratio=.75,
                    scope='FP16+DART75 same four development episodes for candidate screening',
                    selection='First four of frozen subset20, before optimization or outcomes')
    assert reference['recipe']['weight_bits']==reference['recipe']['activation_bits']==16
    spec = dict(arms=list(arms), manifest=manifest, reference=source(REFERENCE/'launch.json'),
                sources={p:source(ROOT/p) for p in (EVALUATOR,'checks/run_navigation_precision_diagnostic.py',
                         'checks/simplevln_env.py','checks/simplevln_policy.py','checks/run_closed_loop_baseline.py',
                         'checks/run_navigation_repair_checked.py','scripts/run_habitat_task_python.sh')},
                runner=source(Path(__file__).resolve()), original_roster=source(ROSTER), subset20=source(QUARTET),
                weights_sha256=reference['model_weights_sha256'], config_sha256=reference['model_config_sha256'],
                smoke_inputs={str(n):source(REFERENCE/f'input_{n}.json') for n in (701,2815)},
                selection='All candidates and baseline eligible. At least baseline successes, at most baseline errors, then lowest pooled real-request P50 and P95.',
                eos='natural', timing='Only actual formal model requests, pooled unrounded HTTP times',
                memory='Whole card, 200 ms sampling, evaluator window including two simulator warmups')
    path=run/'protocol.json'
    if path.exists():
        assert read(path)==spec, 'Common study protocol changed'
    else:
        save(path,spec)
    return spec


def check_engine(service, arm, spec, sources):
    launch=read(service/'launch.json')
    ref=read(REFERENCE/'launch.json')
    assert launch['recipe']==ref['recipe'] and launch['versions']==ref['versions']
    assert launch['model_weights_sha256']==spec['weights_sha256'] and launch['model_config_sha256']==spec['config_sha256']
    assert launch['sources_sha256']==sources and launch['model_name']==spec['manifest']['model']
    assert launch['keep_ratio']==.75 and launch['token']=='dart' and launch['graph']=='on'
    assert launch['variant']==arm and launch['engine']['enable_mp_engine'] is True
    effective=read(service/'effective_inprocess_engine.json')
    assert effective['native_engine_observed'] and effective['executor_class'].endswith('.UniExecutor')
    assert all(effective['effective_engine_config'][k]==v for k,v in EXPECTED_ENGINE.items())
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    native=read(service/'execution_audit.json')
    assert native['first_native_forward_verified'] and native['native_awq_receipt'] is None
    return launch,effective


def requests_and_traces(service, nav, raw):
    """Join by engine request index, verify per-image budgets and both KV streams."""
    by_index={}
    for p in service.glob('prefill_*.json'):
        row=read(p)
        i=row['request_index']
        assert i not in by_index and p.name==f"prefill_{row['trace_id']}.json"
        by_index[i]=(p,row)
    actual=[]
    for ep in raw['episodes']:
        steps=nav/f"episode_{ep['episode_id']}/steps.jsonl"
        for line in steps.read_bytes().splitlines():
            step=json.loads(line)
            if step['model_called']:
                actual.append((ep['episode_id'],step))
    first=4
    end=raw['timing_end_exclusive']
    assert end==first+len(actual) and len(actual)==raw['actual_model_calls']
    # Smokes, simulator warmups, formal requests and the final flush all have traces.
    assert set(by_index)==set(range(end+1))
    evidence=[]
    for i,(eid,step) in enumerate(actual,first):
        pf,r=by_index[i]
        assert r['actual_mode']=='dart' and r['keep_ratio']==.75 and r['prune_before_layer_index']==2
        assert r['complete_prefill'] and r['kv_quant_policy']==0 and r['awq_execution'] is None
        initial,kept=r['image_tokens_per_image'],r['retained_image_tokens_per_image']
        assert len(initial)==step['image_count']==r['image_count'] and kept==[math.ceil(v*.75) for v in initial]
        assert r['original_image_tokens']==sum(initial) and r['retained_image_tokens']==sum(kept)
        removed=sum(initial)-sum(kept)
        assert removed==r['removed'] and removed>0
        prompt=step['usage']['prompt_tokens']
        assert prompt==r['original_length']==r['scheduler_length']==r['lower_layer_kv_length']
        assert r['upper_layer_kv_length']==r['retained_length']==prompt-removed
        positions=r.get('kept_original_positions')
        if positions is None:
            position_sha=r['kept_original_positions_sha256']
        else:
            assert len(positions)==prompt-removed and positions==sorted(set(positions)) and positions[-1]==prompt-1
            position_sha=hashlib.sha256(json.dumps(positions).encode()).hexdigest()
        assert len(position_sha)==64
        dp=service/f"first_decode_{r['trace_id']}.json"
        d=read(dp)
        assert d['request_index']==i and d['trace_id']==r['trace_id'] and d['original_positions_preserved']
        assert d['lower_layer_kv_length']==prompt+1 and d['upper_layer_kv_length']==prompt+1-removed
        assert d['removed']==d['persistent_removed_buffer']==removed
        evidence.append(dict(index=i,episode=eid,step=step['step'],prefill=source(pf),first_decode=source(dp),
                             original_image_tokens=sum(initial),retained_image_tokens=sum(kept),positions_sha256=position_sha))
    return evidence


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
        raw=audit_navigation(nav,service,first_index=2)
        for i,row in enumerate(warmups):
            inspect_timing(service,i,row['usage'])
        assert raw['status']=='complete' and raw['case_count']==4 and not raw['infrastructure_errors'] and not raw['warmup_errors']
        assert [(e['episode_id'],e['trajectory_id']) for e in raw['episodes']]==list(zip(manifest['episodes'],manifest['trajectory_ids']))
        traces=requests_and_traces(service,nav,raw)
        proof=directory/'dart_route_audit.json'
        save(proof,dict(verified=True,verified_requests=len(traces),requests=traces))
        check_engine(service,arm,spec,sources)
        raw.update(group='fp16_dart75',arm=arm,started_utc=started,completed_utc=utc(),model_weights_sha256=launch['model_weights_sha256'],
                   recipe=launch['recipe'],effective_engine=effective['effective_engine_config'],source_sha256=sources,
                   timing_navigation_first_actual_request=4,memory_sampling_target_ms=200,memory_scope=spec['memory'],
                   gpu_samples_sha256=digest(nav/'gpu_samples.csv'),dart_route_evidence=source(proof),
                   trajectory_evidence=trajectory_evidence(nav,manifest['episodes']))
        save(directory/'result.json',raw)
        return raw
    finally:
        end_owned(evaluator)
        end_owned(server)


def run():
    from serve_navigation_fp16_dart75_opt_20261207 import ARMS, MODEL_ID, RUN, files
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    args=p.parse_args()
    assert len(args.arms)==len(set(args.arms)) and ARMS[0]=='baseline'
    RUN.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        for name in LOCKS:
            handle=stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX)
        spec=register(RUN,ARMS,MODEL_ID)
        signature=digest(RUN/'protocol.json')
        images={}
        accepted={}
        for arm in ARMS:
            folder=RUN/'pilot4'/arm
            proof_file=folder/'accepted.json'
            contract=folder/'arm_protocol.json'
            if proof_file.exists():
                p=read(proof_file)
                path=(ROOT/p['source']).resolve()
                assert path.is_relative_to(folder) and p['sha256']==digest(path)
                assert p['protocol']==signature and p['arm_protocol_sha256']==digest(contract)
                orig=read(contract)
                accepted[arm]=read(path)
                assert orig['sources']==accepted[arm]['source_sha256'] and accepted[arm]['arm']==arm
            elif arm in args.arms:
                sources=files(arm)
                details=dict(arm=arm,protocol_sha256=signature,sources=sources)
                if contract.exists():
                    assert read(contract)==details, 'Source changed since registered window'
                else:
                    save(contract,details)
                while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip():
                    save(RUN/'status.json',dict(status='waiting_for_gpu',arm=arm,pid=os.getpid()))
                    time.sleep(15)
                assert shutil.disk_usage(ROOT).free>2*2**30, 'Insufficient disk for window'
                n=1+max((int(d.name[7:]) for d in folder.glob('attempt[0-9]*')),default=0)
                attempt=folder/f'attempt{n:02d}'
                state=dict(status='running',stage='pilot4',arm=arm,pid=os.getpid(),started_utc=utc(),attempt=rel(attempt))
                save(RUN/'status.json',state)
                print('START',arm,state['started_utc'],flush=True)
                try:
                    raw=window(attempt,arm,spec,sources)
                    assert files(arm)==sources, 'Service sources changed during execution'
                    path=attempt/'result.json'
                    save(proof_file,dict(source=rel(path),sha256=digest(path),protocol=signature,arm_protocol_sha256=digest(contract)))
                    accepted[arm]=raw
                except BaseException as err:
                    state.update(status='interrupted',error=repr(err),traceback=traceback.format_exc())
                    save(attempt/'failure.json',state)
                    save(RUN/'status.json',state)
                    raise
                print('ACCEPTED',arm,raw['success_count'],raw['actual_model_calls'],raw['request_median_s'],flush=True)
            else:
                continue
            compact_frames(path.parent/'navigation',images)
        if set(accepted)!=set(ARMS):
            save(RUN/'status.json',dict(status='partial',accepted=list(accepted)))
            return
        base=accepted['baseline']
        rank={}
        for arm,r in accepted.items():
            traces=r['trajectory_evidence']
            before=base['trajectory_evidence']
            assert set(traces)==set(spec['manifest']['episodes']) and all(traces[i]['initial_input_sha256']==before[i]['initial_input_sha256'] for i in traces)
            rank[arm]=dict(successes=r['success_count'],errors=r['error_count'],spl=r['spl'],
                           p50=r['request_median_s'],p95=r['request_p95_s'],peak_mib=r['sampled_whole_card_peak_mib'],
                           complete_trajectory_matches=sum(traces[i]['complete_semantic_trajectory_sha256']==before[i]['complete_semantic_trajectory_sha256'] for i in traces),
                           eligible=r['success_count']>=base['success_count'] and r['error_count']<=base['error_count'],
                           result=read(RUN/'pilot4'/arm/'accepted.json'))
        winner=min((a for a in ARMS if rank[a]['eligible']),key=lambda a:(rank[a]['p50'],rank[a]['p95']))
        selection=dict(winner=winner,pilot=rank,protocol_sha256=signature)
        if (RUN/'selection.json').exists():
            assert selection==read(RUN/'selection.json')
        else:
            save(RUN/'selection.json',selection)
        save(RUN/'status.json',dict(status='gpu_complete',winner=winner,ended_utc=utc()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    run()
