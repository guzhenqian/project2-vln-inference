"""Serial initial/final W4A16 closed-loop validation on the original Habitat episodes."""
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

from audit_navigation_w4a16_latency_20261205 import OUT, REGISTER, REPORT, reference
from audit_navigation_reuse_20261201 import EXPECTED_ENGINE, pairs
from navigation_stage2_common import ROOT, digest, read
from navigation_repair_output_gate import inspect_answer
from run_navigation_latency_navigation_20261120 import compare_trajectories, trajectory_evidence, verify_manifest
from run_navigation_latency_study_20261120 import OPENER, PYTHON, prepare_input, request, utc
from run_navigation_repair_checked import audit_navigation, inspect_timing
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop
from run_navigation_w4a8_gm_selective_jpeg_next_20261204 import cache_audit

RUN = ROOT/'logs/navigation_w4a16_latency_20261205'
ENTRY = ROOT/'checks/serve_navigation_w4a16_latency_20261205.py'
EPOCH = 'checks/run_navigation_vision_evaluator_20261204.py'
PILOT = ROOT/'data/baseline/navigation_repair_20261112/subset20.json'
VARIANTS = ('baseline','cache','kernel','combined')


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def plan(stage):
    audit = read(OUT)
    assert audit['status']=='passed' and digest(REPORT)==audit['source_sha256']
    report = read(REPORT)
    original = read(REGISTER)
    assert digest(REGISTER)==audit['roster_sha256']
    if stage=='pilot4':
        episodes = [read(PILOT)['episodes'][:4]]
    else:
        episodes = [original['episodes'][j:j+10] for j in range(0,100,10)]
    windows=[]
    ids=pairs(original)
    for ordinal, subset in enumerate(episodes):
        if stage=='same100':
            for alg in ('awq','gptq'):
                old=report['groups'][alg+'_w4a16']['batches'][ordinal]
                assert read(ROOT/old['manifest_source'])['episodes']==subset
        windows.append(dict(original, episodes=subset, trajectory_ids=[ids[eid] for eid in subset],
            selection='First four registered pilot cases' if stage=='pilot4' else 'Same ten consecutive registered cases as the historical W4A16 evaluator window',
            scope='W4A16 latency study; original full-policy developer cases, all model and navigation outcomes retained'))
    return report,windows


def end_owned(proc):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid,signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait(timeout=20)


def launch_proc(cmd, directory, env, name):
    with (directory/(name+'_console.log')).open('x') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(directory/(name+'_ownership.json'),dict(pid=p.pid,argv=cmd,group=p.pid,started_utc=utc()))
    return p


def check_service(service, algorithm, variant, cfg, source_hashes):
    launch=read(service/'launch.json')
    group=algorithm+'_w4a16'
    native=reference(algorithm)/'service'
    original=read(native/'launch.json')
    effective=read(service/'effective_inprocess_engine.json')
    assert all(effective['effective_engine_config'][k]==v for k,v in EXPECTED_ENGINE.items())
    assert effective['effective_engine_config']==read(native/'effective_inprocess_engine.json')['effective_engine_config']
    assert launch['engine']==original['engine'] and launch['versions']==original['versions']
    assert launch['group']==group and launch['recipe']==cfg['recipe']
    assert launch['model_weights_sha256']==cfg['model_weights_sha256']
    assert launch['model_config_sha256']==original['model_config_sha256']
    assert launch['sources_sha256']==source_hashes
    exec_audit=read(service/'execution_audit.json')
    receipt=exec_audit['native_awq_receipt']
    assert exec_audit['first_native_forward_verified'] and receipt['verified'] and receipt['module_count']==144
    assert receipt['loaded_quantized_tensor_count']==756
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    repair=read(service/'repair_execution_audit.json')
    assert repair['activation_bits']==16 and repair['weight_bits']==4 and not repair['formal_online_autotune']
    reference_table=read(native/'repair_execution_audit.json')['frozen_launch_table']
    assert all(repair['frozen_launch_table'][k]==reference_table[k] for k in ('shapes','frozen_table_source','representatives','model_weights_sha256'))
    return launch,effective


def run_window(attempt, ordinal, manifest, alg, variant, cfg, sources, args, port):
    name=alg+'_w4a16'
    label=name+'_'+variant
    directory=attempt/('00_'+label)
    service=directory/'service'
    service.mkdir(parents=True)
    model='navigation-repair-'+name
    session=dict(group=name,algorithm=alg,variant=variant,label=label,model_name=model)
    case_path=directory/'case_manifest.json'
    save(case_path,dict(manifest,model=model,dtype='W4A16',latency_study_configuration=session))
    verify_manifest(case_path)
    warm_specs=[dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in (0,1)]
    save(service/'request_plan.json',warm_specs)
    env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1')
    env['PATH']='/usr/lib/wsl/lib:'+env.get('PATH','')
    env.pop('DISPLAY',None)
    env.pop('CUDA_VISIBLE_DEVICES',None)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',port))
    command=[PYTHON,'-B','-u',str(ENTRY),'--group',name,'--variant',variant,'--run-dir',str(service),'--port',str(port)]
    child=evaluator=None
    started=utc()
    try:
        child=launch_proc(command,directory,env,'service')
        deadline=time.monotonic()+args.startup_timeout
        while True:
            assert child.poll() is None, 'Service stopped before serving'
            try:
                with OPENER.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as response:
                    assert json.load(response)['data'][0]['id']==model
                break
            except OSError:
                assert time.monotonic()<deadline, 'Service startup timed out'
                time.sleep(2)
        launch,effective=check_service(service,alg,variant,cfg,sources)
        payloads={i:json.loads(prepare_input(1.,i,'navigation')[-1]) for i in (0,1)}
        old_warm=read(reference(alg)/'input_warmups.json')
        smokes=[]
        for i,spec in enumerate(warm_specs):
            row=request(port,model,spec,payloads,'nonstream',0.)
            resp=row['response']
            gate=inspect_answer(resp)
            expected=old_warm[i]['response']
            gate['paired_text_equal']=resp['choices'][0]['message']['content']==expected['choices'][0]['message']['content']
            gate['paired_usage_equal']=resp['usage']==expected['usage']
            save(directory/f'natural_output_gate_{i}.json',gate)
            smokes.append(row)
            save(directory/'input_warmups.json',smokes)
            assert gate['passed'], 'Natural warmup response invalid'
        for length in (701,2815):
            observed=read(service/f'input_{length}.json')
            expected=read(reference(alg)/'service'/f'input_{length}.json')
            assert all(observed[k]==expected[k] for k in ('input_ids','pixel_values'))
        folder=directory/'navigation'
        cmd=['bash','scripts/run_habitat_task_python.sh','-u',EPOCH,'--policy','memory','--manifest',str(case_path),
             '--output',str(folder),'--endpoint',f'http://127.0.0.1:{port}/v1','--cache-service-dir',str(service)]
        evaluator=launch_proc(cmd,directory,env,'navigation')
        while evaluator.poll() is None:
            assert child.poll() is None, 'Service exited during evaluator run'
            assert time.time()-(directory/'navigation_console.log').stat().st_mtime<1200, 'Evaluator stalled'
            time.sleep(3)
        assert evaluator.returncode==0, 'Evaluator exited unsuccessfully'
        save(directory/'tail_request.json',request(port,model,dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.))
        result=audit_navigation(folder,service,first_index=2)
        for i,r in enumerate(smokes):
            inspect_timing(service,i,r['usage'])
        actual=trajectory_evidence(folder,manifest['episodes'])
        previous={c['episode_id']:c['trajectory'] for c in cfg['cases'] if c['episode_id'] in actual}
        paired=compare_trajectories(previous,actual)
        if variant in ('cache','combined'):
            cache=cache_audit(directory,result)
            for entry in cache['formal_request_receipts']:
                del entry['receipt']
            save(directory/'cache_audit.json',cache)
        assert not result['infrastructure_errors'] and not result['warmup_errors']
        result.update(session=session,started_utc=started,completed_utc=utc(),chunk=ordinal,
            source_sha256=sources,model_weights_sha256=launch['model_weights_sha256'],
            effective_engine=effective['effective_engine_config'],recipe=launch['recipe'],
            trajectory_evidence=actual,paired_historical_comparison=paired,
            timing_navigation_first_actual_request=4,passed_stability=result['error_count']==0,
            gpu_samples_sha256=digest(folder/'gpu_samples.csv'),memory_sampling_target_ms=200,
            memory_scope='Entire evaluator lifetime incl. two evaluator warmups; excludes startup, shape smokes and tail')
        save(directory/'result.json',result)
        return directory/'result.json',result
    finally:
        end_owned(evaluator)
        end_owned(child)
        save(directory/'cleanup.json',dict(completed_utc=utc(),service_pid=child.pid if child else None,
                                           evaluator_pid=evaluator.pid if evaluator else None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('pilot4','same100'),default='pilot4')
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--algorithms',nargs='+',choices=('awq','gptq'),default=['awq','gptq'])
    parser.add_argument('--base-port',type=int,default=26440)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--revision',type=int,default=1)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    assert len(set(args.algorithms))==len(args.algorithms) and args.revision>=1
    report,windows=plan(args.stage)
    from serve_navigation_w4a16_latency_20261205 import kernel_files, source_hashes
    sources=source_hashes(args.variant)
    frozen={'checks/'+name:value for name,value in sources.items()}
    if args.variant in ('kernel','combined'):
        _, selection_files = kernel_files()
        frozen.update({name:digest(ROOT/name) for name in selection_files})
    for name in (rel(Path(__file__).resolve()),EPOCH,'checks/run_navigation_precision_diagnostic.py',
                 'checks/simplevln_policy.py','scripts/run_habitat_task_python.sh',
                 'checks/run_navigation_repair_checked.py','checks/run_navigation_latency_navigation_20261120.py',
                 'checks/check_navigation_awq_dart_request.py','checks/run_navigation_latency_study_20261120.py',
                 'checks/run_navigation_w4a8_gm_selective_jpeg_next_20261204.py'):
        frozen[name]=digest(ROOT/name)
    groups=dict((a,report['groups'][a+'_w4a16']) for a in args.algorithms)
    signature=dict(stage=args.stage,variant=args.variant,revision=args.revision,algorithms=args.algorithms,
        windows=[m['episodes'] for m in windows],sha256=frozen,baseline=rel(REPORT),baseline_sha256=digest(REPORT),
        roster=rel(REGISTER),roster_sha256=digest(REGISTER),reuse_audit=rel(OUT),reuse_audit_sha256=digest(OUT))
    tag='_'.join(args.algorithms)
    run=RUN/f'{args.stage}_{args.variant}_{tag}_v{args.revision}'
    if not args.execute:
        print(json.dumps(dict(status='cpu_verified',run=rel(run),windows=len(windows),episodes=sum(len(m['episodes']) for m in windows),
                              algorithms=args.algorithms,variant=args.variant,frozen_sources=len(frozen),gpu_started=False)))
        return
    signal.signal(signal.SIGTERM,stop)
    with ExitStack() as stack:
        for name in LOCKS:
            handle=stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.mkdir(exist_ok=True,parents=True)
        protocol=run/'protocol.json'
        if protocol.exists(): assert read(protocol)==signature, 'Protocol changed, use new --revision'
        else: save(protocol,signature)
        save(run/'ownership.json',dict(pid=os.getpid(),locks=LOCKS,started_utc=utc()))
        for name,sha in frozen.items():
            dst=run/'source_snapshot'/name
            if not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/name,dst)
            assert digest(dst)==sha
        receipts=[]
        for j,manifest in enumerate(windows):
            for k,(alg,group) in enumerate(groups.items()):
                folder=run/alg/f'chunk{j+1:02d}'
                accepted=folder/'accepted.json'
                if accepted.exists():
                    receipt=read(accepted)
                    p=ROOT/receipt['result_relative_to_root']
                    assert p.resolve().is_relative_to(folder.resolve()) and digest(p)==receipt['sha256']
                    assert receipt['episode_ids']==manifest['episodes'] and receipt['algorithm']==alg
                    receipts.append(receipt)
                    continue
                assert all(digest(ROOT/name)==h for name,h in frozen.items()), 'Runtime changed since freeze'
                occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
                assert not occupied,'Other GPU compute active: '+occupied
                assert shutil.disk_usage(ROOT).free >=3*1024**3
                folder.mkdir(exist_ok=True,parents=True)
                a=1+max([int(p.name[7:]) for p in folder.glob('attempt*') if p.name[7:].isdigit()]+[0])
                attempt=folder/f'attempt{a:02d}'
                attempt.mkdir()
                status=dict(status='running',pid=os.getpid(),started_utc=utc(),algorithm=alg,stage=args.stage,
                            variant=args.variant,chunk=j+1,current_attempt=rel(attempt),complete_windows=len(receipts))
                save(run/'status.json',status)
                print('START',alg,args.variant,j+1,rel(attempt),flush=True)
                try:
                    port=args.base_port+j*2+k+(a-1)*32
                    assert 1024<=port<=65535
                    path,result=run_window(attempt,j+1,manifest,alg,args.variant,group,sources,args,port)
                    assert all(digest(ROOT/name)==h for name,h in frozen.items()),'Source changed during measurement'
                    assert result['case_count']==len(manifest['episodes'])
                    receipt=dict(algorithm=alg,variant=args.variant,episode_ids=manifest['episodes'],
                                 sha256=digest(path),result_relative_to_root=rel(path))
                    save(accepted,receipt)
                    receipts.append(receipt)
                    save(run/'completed.json',receipts)
                    print('COMPLETE',alg,args.variant,j+1,result['success_count'],flush=True)
                except BaseException as exc:
                    status.update(status='failed',error=repr(exc),traceback=traceback.format_exc(),updated_utc=utc())
                    save(attempt/'failure.json',status)
                    save(run/'status.json',status)
                    raise
        save(run/'result.json',dict(status='complete',windows=receipts,completed_utc=utc()))
        save(run/'status.json',dict(status='complete',completed_windows=len(receipts),completed_utc=utc()))


if __name__=='__main__':
    main()
