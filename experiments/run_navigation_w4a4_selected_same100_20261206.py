"""Run the frozen packed W4A4 winner on the complement of its pilot in original100."""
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

import run_navigation_w4a4_pilot_20261206 as pilot
from run_navigation_w4a4_packed_20261206 import PACKED, PRIMARY, files
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop
from navigation_repair_output_gate import inspect_answer
from navigation_stage2_common import ROOT, digest, read
from summarize_w4a8_winner100_20261205 import ENGINE, POLICY_FIELDS, checked_result, rel, source

RUN = pilot.RUN / 'same100_v1'
ROSTER = ROOT / 'data/baseline/navigation_repair_20261112/original100.json'
BASE = ROOT / 'reports/navigation_precision_newsystem_same100_20261201.json'
PILOT_REPORT = ROOT / 'reports/navigation_w4a4_pilot_20261206.json'
ENTRY = 'checks/run_navigation_w4a4_packed_20261206.py'
EVALUATOR = 'checks/run_navigation_vision_evaluator_20261204.py'
MODELS = ('awq', 'gptq')
CHUNK_SIZE = 16


def register():
    full, four = read(ROSTER), pilot.roster()
    ids = full['episodes']
    identity = dict(zip(ids, full['trajectory_ids'], strict=True))
    assert len(ids) == len(identity) == 100 and len(set(four['episodes'])) == 4
    assert all(identity[e] == t for e,t in zip(four['episodes'], four['trajectory_ids'], strict=True))
    assert all(full[k] == four[k] for k in POLICY_FIELDS)
    remaining = [e for e in ids if e not in four['episodes']]
    assert len(remaining) == 96
    chunks = []
    for offset in range(0,len(remaining),CHUNK_SIZE):
        part = remaining[offset:offset+CHUNK_SIZE]
        chunks.append(dict(full, episodes=part, trajectory_ids=[identity[e] for e in part],
                           selection='Original100 order, excluding the four frozen pilot cases, consecutive window',
                           scope='Frozen W4A4 packed winner validation on original100 development cases'))
    table = read(PACKED)
    assert table['original_selection_sha256'] == digest(PRIMARY)
    for selection in (table,read(PRIMARY)):
        for name,value in selection['kernel_sources'].items():
            assert digest(ROOT/'checks'/name) == value, name
        for name,value in selection['native_files'].items():
            assert digest(ROOT/name) == value, name
    base, pilot_report = read(BASE), read(PILOT_REPORT)
    assert base['status']=='complete' and base['roster']==ids and base['roster_sha256']==digest(ROSTER)
    registry = {}
    for model in MODELS:
        group = model+'_w4a4'
        binding = pilot.legacy_binding(group)
        sources, extras = files(binding,'combined')
        original = base['groups'][group]
        assert original['status']=='complete' and original['case_count']==100
        assert original['recipe']==binding['recipe'] and original['model_weights_sha256']==binding['model_weights_sha256']
        assert {c['episode_id']:c['trajectory_id'] for c in original['cases']}==identity
        seen = []
        for b in original['batches']:
            raw = checked_result(ROOT/b['source'],b['source_sha256'])
            m = read(ROOT/b['manifest_source'])
            assert digest(ROOT/b['manifest_source'])==b['manifest_sha256']==raw['manifest_sha256']
            assert all(m[k]==full[k] for k in POLICY_FIELDS) and all(identity[e]==t for e,t in zip(m['episodes'],m['trajectory_ids'],strict=True))
            assert b['session']['arm']=='original' and b['session']['group']==group
            assert b['recipe']==binding['recipe'] and b['model_weights_sha256']==binding['model_weights_sha256']
            assert b['timing_first_actual']==4 and b['timing_end_exclusive']-4==raw['actual_model_calls']
            for name,value in b['supporting_sources_sha256'].items():
                assert digest(ROOT/name)==value, name
            effective = read((ROOT/b['source']).parent/'service/effective_inprocess_engine.json')
            cfg = effective['effective_engine_config']
            assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
            assert cfg==b['effective_engine'] and cfg['enable_mp_engine'] is False and all(cfg[k]==v for k,v in ENGINE.items())
            memory = b['memory_window']
            assert memory['target_interval_ms']==200 and set(memory['case_ids'])==set(m['episodes'])
            assert digest(ROOT/memory['source'])==memory['sha256'] and memory['peak_mib']==raw['sampled_whole_card_peak_mib']
            seen.extend(m['episodes'])
        assert len(seen)==len(set(seen))==100
        folder = pilot.RUN/f'combined_{model}_v2'
        prot = read(folder/'protocol.json')
        rec = read(folder/'accepted.json')
        path = (ROOT/rec['source']).resolve()
        assert path.is_relative_to(folder) and rec['protocol_sha256']==digest(folder/'protocol.json')
        raw = checked_result(path,rec['sha256'])
        assert prot['arm']=='combined' and prot['group']==group and prot['manifest']==four
        assert prot['sources']==sources and prot['extra_sources']==extras
        weights = binding['model_weights_sha256']
        assert prot['weights']==raw['model_weights_sha256']==weights==table['models'][group]['weights_sha256']
        winner = pilot_report['measurements'][model]['packed']
        assert winner['audit']['result']==source(path) and set(winner['cases'])==set(four['episodes'])
        assert winner['audit']['kernel']['layout_module_counts']=={'packed_mma':144}
        assert winner['audit']['kernel']['packed_decode_capture']['receipt']['packed_dp4a_capture_modules']==144
        pilot.system.execution_gate(path.parent/'service',binding,sources)
        registry[model] = dict(group=group, weights=weights, pilot_acceptance=source(folder/'accepted.json'),
            pilot_result=source(path), sources=sources, extra_sources=extras,
            baseline_batches=[dict(source=b['source'],sha256=b['source_sha256'],case_ids=b['memory_window']['case_ids'])
                              for b in original['batches']])
    protocol = dict(roster=source(ROSTER), baseline=source(BASE), pilot_report=source(PILOT_REPORT),
        selection=source(PACKED), primary_selection=source(PRIMARY), reused=four['episodes'], new=remaining,
        windows=[c['episodes'] for c in chunks], models=registry, evaluator=source(ROOT/EVALUATOR),
        runner=source(Path(__file__).resolve()), counts=dict(baseline_reused=200,candidate_reused=8,candidate_new=192))
    return chunks,protocol


def run_window(directory,model,manifest,binding,protocol):
    group = model+'_w4a4'
    model_id = 'navigation-repair-'+group
    service = directory/'service'
    service.mkdir(parents=True)
    smokes = [dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in (0,1)]
    save(service/'request_plan.json',smokes)
    case_file = directory/'case_manifest.json'
    save(case_file,dict(manifest,model=model_id,dtype='W4A4'))
    pilot.old.navigation.verify_manifest(case_file)
    env = {k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_') and k not in ('CUDA_VISIBLE_DEVICES','DISPLAY')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1',PATH='/usr/lib/wsl/lib:'+env['PATH'])
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0))
        port = probe.getsockname()[1]
    fixed = pilot.old.fixed
    cmd = [pilot.process.PYTHON,'-B','-u',ENTRY,'--serve','--group',group,'--arm','combined','--run-dir',str(service),'--port',str(port)]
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
        launch,effective,_ = pilot.system.execution_gate(service,binding,protocol['sources'])
        assert launch['extra_sources_sha256']==protocol['extra_sources']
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
        pilot.system.execution_gate(service,binding,protocol['sources'])
        assert raw['status']=='complete' and raw['case_count']==len(manifest['episodes'])
        assert not raw['infrastructure_errors'] and not raw['warmup_errors']
        assert {(e['episode_id'],e['trajectory_id']) for e in raw['episodes']}==set(zip(manifest['episodes'],manifest['trajectory_ids']))
        install = read(service/'w4a4_kernel_install.json')
        capture = read(service/'w4a4_packed_capture.json')
        assert install['selection_sha256']==capture['selection_sha256']==digest(PACKED)
        assert install['layout_module_counts']=={'packed_mma':144} and capture['packed_dp4a_capture_modules']==144
        assert install['additional_weight_bytes']==1845043200
        raw.update(group=group,arm='combined',started_utc=started,completed_utc=pilot.system.utc(),
            model_weights_sha256=launch['model_weights_sha256'],recipe=launch['recipe'],effective_engine=effective['effective_engine_config'],
            source_sha256=protocol['sources'],timing_navigation_first_actual_request=4,
            gpu_samples_sha256=digest(folder/'gpu_samples.csv'),trajectory_evidence=pilot.old.navigation.trajectory_evidence(folder,manifest['episodes']))
        save(directory/'result.json',raw)
        return raw
    finally:
        pilot.process.end_owned(evaluator)
        pilot.process.end_owned(server)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    chunks,protocol = register()
    if not args.execute:
        print(json.dumps(protocol['counts']))
        return
    signal.signal(signal.SIGTERM,stop)
    RUN.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        own = locks.enter_context((RUN/'controller.lock').open('a+'))
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in LOCKS:
            lock = locks.enter_context((ROOT/name).open('a+'))
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print('WAITING for GPU lock',name,flush=True)
                fcntl.flock(lock,fcntl.LOCK_EX)
        if (RUN/'protocol.json').exists():
            assert read(RUN/'protocol.json')==protocol, 'Frozen protocol changed'
        else:
            save(RUN/'protocol.json',protocol)
        save(RUN/'ownership.json',dict(pid=os.getpid(),locks=list(LOCKS),started_utc=pilot.system.utc()))
        accepted = []
        print('REGISTERED',protocol['counts'],flush=True)
        for model in MODELS:
            binding = pilot.legacy_binding(model+'_w4a4')
            for seq,manifest in enumerate(chunks,1):
                folder = RUN/model/f'chunk{seq:02d}'
                receipt = folder/'accepted.json'
                if receipt.exists():
                    rec = read(receipt)
                    path = (ROOT/rec['source']).resolve()
                    assert path.is_relative_to(folder) and digest(path)==rec['sha256']
                    assert rec['episode_ids']==manifest['episodes'] and rec['protocol_sha256']==digest(RUN/'protocol.json')
                    accepted.append(rec)
                    continue
                assert files(binding,'combined')==(protocol['models'][model]['sources'],protocol['models'][model]['extra_sources'])
                while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip():
                    save(RUN/'status.json',dict(status='waiting_for_gpu',model=model,chunk=seq,checked_utc=pilot.system.utc()))
                    time.sleep(30)
                assert shutil.disk_usage(ROOT).free>3*2**30, 'Insufficient free disk for this window'
                number = 1+max((int(d.name[7:]) for d in folder.glob('attempt[0-9]*')),default=0)
                directory = folder/f'attempt{number:02d}'
                state = dict(status='running',pid=os.getpid(),model=model,chunk=seq,current_attempt=rel(directory),
                    episode_ids=manifest['episodes'],accepted_new_windows=len(accepted),started_utc=pilot.system.utc())
                save(RUN/'status.json',state)
                print('START',model,seq,directory.name,state['started_utc'],flush=True)
                try:
                    raw = run_window(directory,model,manifest,binding,protocol['models'][model])
                    path = directory/'result.json'
                    rec = dict(source=rel(path),sha256=digest(path),episode_ids=manifest['episodes'],model=model,
                               protocol_sha256=digest(RUN/'protocol.json'),completed_utc=raw['completed_utc'])
                    save(receipt,rec)
                    accepted.append(rec)
                    print('ACCEPTED',model,seq,raw['case_count'],raw['success_count'],raw['actual_model_calls'],raw['completed_utc'],flush=True)
                except BaseException as exc:
                    state.update(status='interrupted',error=repr(exc),traceback=traceback.format_exc(),updated_utc=pilot.system.utc())
                    save(directory/'failure.json',state)
                    save(RUN/'status.json',state)
                    raise
        save(RUN/'status.json',dict(status='gpu_complete',accepted=accepted,completed_utc=pilot.system.utc()))


if __name__=='__main__':
    main()
