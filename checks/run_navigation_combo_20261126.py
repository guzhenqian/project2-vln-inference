"""Sequential, resumable 150-case comparison; never edits old runs or weights."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import time
import traceback

from navigation_stage2_common import ROOT, SOURCES, read, write, digest
from run_navigation_latency_study_20261120 import PYTHON, OPENER, request, build_plan, stop_owned, quantile
from check_navigation_awq_dart_request import prepare_input
from navigation_repair_output_gate import inspect_answer
from run_navigation_repair_checked import audit_navigation
from run_navigation_latency_navigation_20261120 import trajectory_evidence, compare_trajectories

COMBINATIONS = {
    'awq_dart75': ('awq_w4a16','dart'), 'awq_sparse75': ('awq_w4a16','sparsevlm'),
    'gptq_dart75': ('gptq_w4a16','dart'), 'gptq_sparse75': ('gptq_w4a16','sparsevlm'),
}
CONTROLS = {'fp16':('fp16','none'), 'awq':('awq_w4a16','none'), 'gptq':('gptq_w4a16','none')}
GROUPS = {**COMBINATIONS, **CONTROLS}
POLICY = {'checks/simplevln_policy.py':'e73eb87dfa0946a42fc9b8efb4e1911ac41e382478a0ace24e5e5e19cd8132bc',
          'checks/run_navigation_precision_diagnostic.py':'5f8be04ae9b9b78461a8b7c3762b77ae637203d527e1e99c88d6f62a36a27caf'}
RUNTIME = sorted(set(SOURCES+['navigation_w4a16_fix_runtime.py','navigation_repair_runtime.py',
    'navigation_repair_module_map.py','serve_navigation_repair.py','navigation_w4a16_candidate_kernels.py',
    'navigation_w4a16_repair_kernels.py','navigation_awq_dart_runtime.py','navigation_dart_selection.py',
    'navigation_latency_inprocess_20261120.py','navigation_combo_runtime_20261126.py',
    'navigation_combo_module_map_20261126.py','serve_navigation_combo_20261126.py']))


def utc():
    return datetime.now(timezone.utc).isoformat()


def status(run, **kw):
    path = run/'status.json'
    old = read(path) if path.exists() else {}
    old.update(updated_utc=utc(), **kw)
    write(path, old, exclusive=False)


def freeze(run):
    assert not run.exists(), 'Use a fresh run or --resume'
    run.mkdir(parents=True)
    originals = [ROOT/f'data/baseline/overnight200_fp16_20261031/batch_{n:02d}.json' for n in (1,2,3)]
    batches = [read(p) for p in originals]
    episodes = [str(e) for b in batches for e in b['episodes']]
    trajectories = [str(t) for b in batches for t in b['trajectory_ids']]
    assert len(episodes) == len(set(episodes)) == len(trajectories) == 150
    assert episodes[:100] == list(map(str,read(ROOT/'data/baseline/navigation_repair_20261112/original100.json')['episodes']))
    for p,h in POLICY.items(): assert digest(ROOT/p) == h
    manifest = dict(batches[0], episodes=episodes, trajectory_ids=trajectories,
        scope='Original frozen150 development cases; four quantization x token combinations plus three controls',
        source_precision='FP16 inference; optional language-only W4A16 group128 asymmetric, activation/vision/KV FP16',
        backend='LMDeploy0.11.1 uni in-process interval2 full-prefill3072; verified compact decode graph',
        version='navigation_combo150_20261126')
    manifest.pop('batch',None)
    write(run/'original150.json',manifest)
    for b in batches:
        assert digest(ROOT/b['dataset_path'].format(split=b['split'])) == b['source_annotation_sha256']
    scene_hashes = {s['path']:s['sha256'] for b in batches for s in b['scene_files']}
    for p,h in scene_hashes.items(): assert digest(ROOT/p) == h, p
    protocol = dict(created_utc=utc(), combinations=COMBINATIONS,controls=CONTROLS,case_count_per_group=150,
        case_count_combinations=600,case_count_controls=450, fixed_cells=['0_18','0_64','1_18','1_64'],
        repeats=10,warmups=2,chunk_size=10,original_manifests={str(p.relative_to(ROOT)):digest(p) for p in originals},
        scene_hashes=scene_hashes, policy_sha256=POLICY,
        runtime_sha256={n:digest(ROOT/'checks'/n) for n in RUNTIME},
        controller_sha256=digest(__file__), roster_sha256=digest(run/'original150.json'),
        quality_selection='Report all four; quality/stability first, then matched end-to-end P95/memory. No statistical noninferiority claim from development150.',
        validation='Four-cell graph/eager token identity; natural output format; same full episode1250 semantic trajectory; real graph replay/compact KV audit.',
        exclusions='Warmups, fixed-shape requests and validation episode are excluded from formal150. Quality errors remain in denominator.',
        timing='Matched fixed-input speed is distinct from closed-loop request distributions. No adding single-method gains.',
        recovery='Keep completed 10-case batches; preserve failed attempts; resume only unchanged source/protocol. Never silently drop a case.')
    write(run/'protocol.json',protocol)
    status(run,status='prepared',formal_completed_cases=0)
    return protocol


def verify_sources(run):
    p = read(run/'protocol.json')
    assert digest(run/'original150.json') == p['roster_sha256']
    assert digest(__file__) == p['controller_sha256'], 'Controller changed; create a fresh run instead of mixing evidence'
    for n,h in p['runtime_sha256'].items(): assert digest(ROOT/'checks'/n) == h, n
    for n,h in POLICY.items(): assert digest(ROOT/n) == h, n


class Session:
    def __init__(self, directory, label, graph):
        self.directory,self.label,self.graph = directory,label,graph
        self.group,self.token = GROUPS[label]
        self.model = 'navigation-combo-'+self.group+'-'+self.token
        self.port = 24526
        self.service = directory/'service'
        self.child = self.evaluator = None
        self.index = 0
        self.payloads = {s:json.loads(prepare_input(1.,s,'navigation')[-1]) for s in (0,1)}

    def start(self, plan=None):
        self.service.mkdir(parents=True)
        if plan is not None: write(self.service/'request_plan.json',plan)
        env = {k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_')}
        env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1',
                   PROJECT2_LATENCY_INPROCESS='1')
        env['PATH'] = '/usr/lib/wsl/lib:'+env.get('PATH','')
        env.pop('DISPLAY',None);env.pop('CUDA_VISIBLE_DEVICES',None)
        if self.group != 'fp16':
            env['PROJECT2_W4A16_REPAIR_TABLE'] = str(ROOT/f'logs/navigation_repair_20261112/initial_sequence_v1/w4_screens/{self.group}/service/repair_execution_audit.json')
        self.env = env
        command = [PYTHON,'-B','-u','checks/serve_navigation_combo_20261126.py','--group',self.group,
            '--token',self.token,'--graph',self.graph,'--run-dir',str(self.service),'--port',str(self.port)]
        with socket.socket() as probe:
            # A just-closed HTTP service can leave TIME_WAIT sockets. Reuse
            # that address, but still reject an actually listening service.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1',self.port))
        with (self.directory/'service_console.log').open('x') as console:
            self.child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
        write(self.directory/'ownership.json',dict(service_pid=self.child.pid,controller_pid=os.getpid(),argv=command,created_utc=utc()))
        deadline = time.monotonic()+1200
        while True:
            assert self.child.poll() is None, 'Service startup failed: '+str(self.directory)
            try:
                with OPENER.open(f'http://127.0.0.1:{self.port}/v1/models',timeout=3) as response:
                    assert json.load(response)['data'][0]['id'] == self.model
                break
            except OSError:
                assert time.monotonic()<deadline,'Service startup timeout'
                time.sleep(2)
        assert read(self.service/'execution_audit.json')['first_native_forward_verified']
        assert read(self.service/'effective_inprocess_engine.json')['native_engine_observed']
        if self.graph=='on': assert read(self.service/'startup_graph_capture.json')['actual_capture_observed']

    def request(self, spec):
        value = request(self.port,self.model,spec,self.payloads,'nonstream',.2)
        value['request_index'] = self.index
        self.index += 1
        return value

    def fixed(self, plan):
        rows = []
        for spec in plan:
            row = self.request(spec)
            if spec['phase']=='input_warmup':
                gate = inspect_answer(row['response'])
                assert gate['passed'], gate
            rows.append(row)
            write(self.directory/'fixed_requests.json',rows,exclusive=False)
        metrics = {}
        for sample in (0,1):
            for count in (18,64):
                chosen = [r for r in rows if r['spec']['phase']=='measured' and r['spec']['sample']==sample and r['spec']['tokens']==count]
                assert len(chosen)==10
                outputs = {tuple(r['output_tokens']) for r in chosen}
                assert len(outputs)==1,'Nondeterministic fixed-input outputs'
                times,pre,vision,decode = [],[],[],[]
                for r in chosen:
                    timing = read(self.service/f"timing_{r['request_index']:03d}.json")
                    steps = timing['steps']
                    assert steps[0]['phase']=='prefill' and steps[0]['rows']==r['usage']['prompt_tokens']
                    dec = steps[1:]
                    assert dec and all(s['phase']=='decode' and s['execution_mode']==('replay' if self.graph=='on' else 'eager') for s in dec)
                    times.append(r['http_total_s']);pre.append(steps[0]['timers']['language']['cuda_interval_ms'])
                    vision.append(steps[0]['timers']['vision']['cuda_interval_ms'])
                    decode.append(statistics.mean(s['timers']['model']['cuda_interval_ms'] for s in dec))
                metrics[f'{sample}_{count}'] = dict(http_p50_s=statistics.median(times),http_p95_s=quantile(times,.95),
                    prefill_language_p50_ms=statistics.median(pre),prefill_vision_p50_ms=statistics.median(vision),
                    decode_p50_ms_per_actual_forward=statistics.median(decode),output_tokens=list(next(iter(outputs))))
        if self.token!='none':
            traces = [read(p) for p in self.service.glob('prefill_*.json')]
            assert len(traces)==len(rows)
            for t in traces:
                assert t['actual_mode']==self.token and t['keep_ratio']==.75 and t['removed']>0
                assert t['prune_before_layer_index']==(3 if self.token=='sparsevlm' else 2)
                assert t['retained_image_tokens']==sum(t['retained_image_tokens_per_image'])
                assert t['awq_execution']['verified'] and t['awq_execution']['module_count']==144
            write(self.directory/'compact_kv_audit.json',dict(passed=True,prefills=len(traces),
                removed_counts=sorted({t['removed'] for t in traces}),prune_layer=traces[0]['prune_before_layer_index']))
        write(self.directory/'fixed_result.json',dict(passed=True,graph=self.graph,metrics=metrics,
            sources_sha256=read(self.service/'launch.json')['sources_sha256']))
        return metrics

    def navigate(self, manifest, folder):
        manifest = dict(manifest,model=self.model,dtype='FP16' if self.group=='fp16' else 'W4A16',
                        combo_label=self.label,token_method=self.token,token_keep_ratio=1. if self.token=='none' else .75)
        manifest_path = folder.with_suffix('.manifest.json')
        write(manifest_path,manifest)
        start_index = self.index
        command = ['bash','scripts/run_habitat_task_python.sh','-u','checks/run_navigation_precision_diagnostic.py',
            '--policy','memory','--manifest',str(manifest_path),'--output',str(folder),'--endpoint',f'http://127.0.0.1:{self.port}/v1']
        with folder.with_suffix('.console.log').open('x') as console:
            self.evaluator = subprocess.Popen(command,cwd=ROOT,env=self.env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
        write(folder.with_suffix('.ownership.json'),dict(pid=self.evaluator.pid,argv=command,started_utc=utc()))
        while self.evaluator.poll() is None:
            assert self.child.poll() is None,'Service died during navigation'
            assert shutil.disk_usage(ROOT).free > 8*1024**3,'Disk below 8 GiB; preserving partial run'
            time.sleep(3)
        assert self.evaluator.returncode==0,'Evaluator failed: '+str(folder)
        summary = read(folder/'summary.json')
        from navigation_precision_quality import verify_step
        calls = 0
        for ep in summary['episodes']:
            for line in (folder/('episode_'+str(ep['episode_id']))/'steps.jsonl').read_text().splitlines():
                row=json.loads(line);verify_step(row);calls+=int(row['model_called'])
        self.index += calls+2
        tail = self.request(dict(phase='flush',sample=0,tokens=18,repeat=0))
        write(folder.with_suffix('.tail.json'),tail)
        evidence = trajectory_evidence(folder,manifest['episodes'])
        write(folder.with_suffix('.trajectory_evidence.json'),evidence)
        if self.graph=='on':
            audited = audit_navigation(folder,self.service,start_index)
            write(folder.with_suffix('.audited.json'),audited)
            return audited,evidence
        return summary,evidence

    def close(self):
        stop_owned(self.evaluator);stop_owned(self.child)


def slice_manifest(manifest,start,count):
    result = dict(manifest,episodes=manifest['episodes'][start:start+count],
                  trajectory_ids=manifest['trajectory_ids'][start:start+count])
    assert len(result['episodes'])==count
    return result


def validate(run,label):
    verify_sources(run)
    directory = run/'validation'/label
    passed = directory/'passed.json'
    if passed.exists(): return read(passed)
    directory.mkdir(parents=True,exist_ok=True)
    plan = build_plan([(0,18),(0,64),(1,18),(1,64)],2,10)
    results = {}
    for graph in (('off','on') if label in COMBINATIONS else ('on',)):
        target = directory/graph
        if (target/'result.json').exists():
            cached=read(target/'service/launch.json')
            assert cached['group']==GROUPS[label][0] and cached['token']==GROUPS[label][1] and cached['graph']==graph
            assert cached['sources_sha256']==read(run/'protocol.json')['runtime_sha256'], 'Cached runtime differs'
            results[graph]=read(target/'result.json');continue
        assert not target.exists(),'Unfinished validation preserved; inspect before restarting'
        status(run,status='validating',active_group=label,graph=graph)
        session=Session(target,label,graph)
        try:
            session.start(plan)
            fixed=session.fixed(plan)
            navigation=evidence=None
            if label in COMBINATIONS:
                manifest=slice_manifest(read(run/'original150.json'),0,1)
                navigation,evidence=session.navigate(manifest,target/'single1250')
                assert navigation['error_count']==0,'Single-case format/stability failure'
            result=dict(fixed=fixed,navigation=navigation,trajectory=evidence)
            write(target/'result.json',result);results[graph]=result
        finally:session.close()
    if label in COMBINATIONS:
        a,b=results['off'],results['on']
        assert all(a['fixed'][k]['output_tokens']==b['fixed'][k]['output_tokens'] for k in a['fixed']), 'Graph/reference output token mismatch'
        compared=compare_trajectories(a['trajectory'],b['trajectory'])
        assert compared['all_initial_inputs_equal'] and compared['all_semantic_trajectories_equal'], 'Graph/reference navigation mismatch'
    else:compared=None
    result=dict(passed=True,label=label,created_utc=utc(),graph_reference_trajectory_comparison=compared,
                fixed=results['on']['fixed'],runtime_sha256=read(run/'protocol.json')['runtime_sha256'])
    write(passed,result)
    print('COMBO_VALIDATED',label,flush=True)
    return result


def export_progress(run):
    manifest=read(run/'original150.json');groups={}
    for label in GROUPS:
        files=sorted((run/'formal'/label).glob('chunk_*.audited.json'))
        rows=[read(p) for p in files]
        episodes=[e for r in rows for e in r['episodes']]
        if not episodes:continue
        assert len({e['episode_id'] for e in episodes})==len(episodes)
        times=[];first_inputs={};steps=0;collisions=0
        for p in files:
            folder=p.with_name(p.name.replace('.audited.json',''))
            for ep in read(p)['episodes']:
                records=[json.loads(line) for line in (folder/('episode_'+ep['episode_id'])/'steps.jsonl').read_text().splitlines()]
                times.extend(r['model_request_s'] for r in records if r['model_called'])
                first=records[0]
                first_inputs[ep['episode_id']]=dict(request_text=first['request_text'],request_image_sha256=first['request_image_sha256'])
                steps+=len(records);collisions+=ep['collisions']
        groups[label]=dict(completed_cases=len(episodes),success_count=sum(e['success'] for e in episodes),
            sr=sum(e['success'] for e in episodes)/len(episodes),spl=sum(e['spl'] for e in episodes)/len(episodes),
            error_count=sum(e['errors'] for e in episodes),actual_requests=len(times),
            http_p50_s=statistics.median(times),http_p95_s=quantile(times,.95),
            peak_mib=max(r['sampled_whole_card_peak_mib'] for r in rows),
            collisions_per100_actions=100*collisions/steps,episodes=episodes,initial_inputs=first_inputs)
    for i,a in enumerate(groups):
        for b in list(groups)[i+1:]:
            overlap=set(groups[a]['initial_inputs'])&set(groups[b]['initial_inputs'])
            assert all(groups[a]['initial_inputs'][e]==groups[b]['initial_inputs'][e] for e in overlap),'First-input mismatch'
    result=dict(updated_utc=utc(),status='complete' if len(groups)==7 and all(g['completed_cases']==150 for g in groups.values()) else 'in_progress',
                planned_cases_per_group=150,groups=groups,run=str(run.relative_to(ROOT)))
    write(run/'comparison.json',result,exclusive=False)
    write(ROOT/'reports/navigation_combo150_progress_20261126.json',result,exclusive=False)
    return result


def formal(run,label):
    verify_sources(run)
    assert all((run/'validation'/g/'passed.json').exists() for g in GROUPS),'All seven acceptance gates required'
    directory=run/'formal'/label;directory.mkdir(parents=True,exist_ok=True)
    remaining=[i for i in range(15) if not (directory/f'chunk_{i:02d}.audited.json').exists()]
    if not remaining:return
    attempts=directory/'sessions';attempts.mkdir(exist_ok=True)
    target=attempts/f'{len(list(attempts.iterdir())):02d}'
    session=Session(target,label,'on')
    try:
        session.start()
        for sample in (0,1):
            row=session.request(dict(phase='input_warmup',sample=sample,tokens=0,repeat=0))
            assert inspect_answer(row['response'])['passed']
        for i in remaining:
            verify_sources(run)
            assert shutil.disk_usage(ROOT).free>15*1024**3,'Insufficient free disk for another chunk'
            folder=directory/f'chunk_{i:02d}'
            assert not folder.exists(),'Unfinished chunk preserved; inspect before resuming'
            status(run,status='formal_running',active_group=label,active_chunk=i,graph='on')
            result,_=session.navigate(slice_manifest(read(run/'original150.json'),i*10,10),folder)
            assert result['case_count']==10
            comparison=export_progress(run)
            status(run,formal_completed_cases=sum(g['completed_cases'] for g in comparison['groups'].values()))
            print('COMBO_CHUNK_COMPLETE',label,i,result['success_count'],flush=True)
    finally:session.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('prepare','validate','formal','all'),default='all')
    parser.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    run=args.output.resolve();assert run.is_relative_to(ROOT/'logs')
    locks=[]
    for name in ('logs/navigation_latency_study_20261120.lock','tmp/navigation_repair_gpu.lock'):
        lock=(ROOT/name).open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    if args.resume:verify_sources(run)
    else:freeze(run)
    write(run/'controller_ownership.json',dict(pid=os.getpid(),started_utc=utc()),exclusive=False)
    if args.phase=='prepare':return
    try:
        if args.phase in ('validate','all'):
            for label in args.groups:validate(run,label)
        if args.phase in ('formal','all'):
            for label in args.groups:formal(run,label)
        result=export_progress(run)
        status(run,status='complete' if result['status']=='complete' else 'validation_complete' if args.phase=='validate' else 'partial_complete',active_group=None)
    except BaseException as error:
        status(run,status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise


if __name__=='__main__':main()
