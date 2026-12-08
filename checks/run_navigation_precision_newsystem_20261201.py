"""Serial resumable repaired W4A4/W8A16 same100 under the unified new system.

--check-only performs CPU checks; --execute is required to start owned GPU work.
Stage1 must already have a complete audited four-group same100 report.
"""
import argparse
import copy
from datetime import datetime, timezone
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

from serve_navigation_precision_newsystem_20261201 import (
    ROOT, GROUPS, ENGINE, read, digest, legacy_binding, expected_sources)

RUN = ROOT/'logs/navigation_quant_20261201'
DATA = ROOT/'data/baseline/navigation_quant_20261201'
SERVICE = 'checks/serve_navigation_precision_newsystem_20261201.py'
PYTHON = '/home/guzhenqian/.venvs/project2/bin/python'
LOCKS = ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock')
STAGE1_REPORT = ROOT/'reports/navigation_w4a8_same100_20261201.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def unchanged(sources):
    for path, expected in sources.items():
        assert digest(ROOT/path) == expected, 'Frozen source changed: '+path


def stage1_gate(path):
    report = read(path)
    assert report['status'] == 'complete', 'Stage1 audited report is not complete'
    groups = report['groups']
    assert set(groups) == {'awq_old_w4a8','awq_candidate','gptq_old_w4a8','gptq_candidate'}
    assert all(group['case_count'] == 100 for group in groups.values()), 'Stage1 must contain four complete100 groups'
    group_sha = hashlib.sha256(json.dumps(groups,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return dict(path=rel(path),sha256=digest(path),groups_sha256=group_sha,status='complete',
        snapshot=rel(RUN/'stage2_stage1_completion_snapshot.json'),groups={key:value['case_count'] for key,value in groups.items()})


def plan(groups):
    manifest = read(DATA/'same100.json')
    original = read(ROOT/'data/baseline/navigation_repair_20261112/original100.json')
    assert len(manifest['episodes']) == len(set(manifest['episodes'])) == 100
    assert manifest['episodes'] == original['episodes'] and manifest['trajectory_ids'] == original['trajectory_ids']
    from audit_navigation_w4a8_reuse_20261201 import POLICY_KEYS
    assert all(manifest[k] == original[k] for k in POLICY_KEYS)
    chunks = []
    for number, start in enumerate(range(0,100,20),1):
        value = copy.deepcopy(manifest)
        value.update(episodes=manifest['episodes'][start:start+20],trajectory_ids=manifest['trajectory_ids'][start:start+20],
            scope='20261201 stage2 same100 checkpoint; original author policy and repaired precision rules',
            selection=f'Outcome-independent consecutive original100 chunk {number}/5; all failures retained')
        chunks.append(dict(index=number,manifest=rel(DATA/f'precision_chunk{number:02d}.json'),value=value))
    bindings = {group:legacy_binding(group) for group in groups}
    old_protocol = read(ROOT/'logs/navigation_w4a8_opt_20261130/navigation20_v1/protocol.json')
    sources = dict(old_protocol['source_sha256'])
    for binding in bindings.values():
        sources.update({'checks/'+name:sha for name,sha in expected_sources(binding).items()})
    for name in (rel(Path(__file__)), 'checks/audit_navigation_w4a8_reuse_20261201.py',
                 'checks/navigation_repair_output_gate.py','checks/check_navigation_awq_dart_request.py',
                 'checks/collect_navigation_stage2.py','checks/run_navigation_w4a16_fixes.py',
                 'checks/summarize_navigation_latency_20261120.py','setup/navigation-precision-20261110.json'):
        sources[name] = digest(ROOT/name)
    unchanged(sources)
    return dict(schema_version=1,groups=list(groups),case_count_per_group=100,planned_new_evaluations=100*len(groups),
        same100_manifest=rel(DATA/'same100.json'),same100_manifest_sha256=digest(DATA/'same100.json'),
        chunks=chunks,legacy_bindings=bindings,frozen_sources_sha256=sources,common_engine=ENGINE,
        timing='Exclude two explicit natural shape smokes, two evaluator warmups, and final natural flush. Recompute quantiles from raw requests.',
        memory='Whole-card 200ms samples for each original evaluator lifetime, including evaluator warmups/environment; excludes service startup/shape smokes/flush.',
        evidence_scope='No matched four-cell new-system evidence is claimed. Reuse only repaired recipe/weight/kernel identities; validate natural smoke and effective execution anew.',
        resume_policy='Reuse only accepted completed20 checkpoints with matching result SHA and roster; preserve failed attempts and create a new numbered attempt.')


def prepare(protocol, stage1):
    path = RUN/'stage2_protocol.json'
    value = dict(protocol,stage1_completion_binding=stage1)
    if path.exists():
        existing = read(path)
        prior = existing['stage1_completion_binding']
        assert digest(ROOT/prior['snapshot']) == prior['sha256'], 'Stage1 completion snapshot changed'
        assert prior['groups_sha256'] == stage1['groups_sha256'], 'Stage1 facts changed after stage2 started'
        value['stage1_completion_binding'] = prior
        assert existing == value, 'Stage2 protocol changed after execution was prepared'
    else:
        snapshot = ROOT/stage1['snapshot']
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        if not snapshot.exists():
            shutil.copyfile(ROOT/stage1['path'],snapshot)
        assert digest(snapshot) == stage1['sha256']
        save(path,value)
    for chunk in protocol['chunks']:
        target = ROOT/chunk['manifest']
        if target.exists():
            assert read(target) == chunk['value']
        else:
            save(target,chunk['value'])
    for name, sha in protocol['frozen_sources_sha256'].items():
        target = RUN/'stage2_source_snapshot'/name
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target)
        assert digest(target) == sha


def table_contract(table):
    keys = ('frozen','prepared_projection_count','allowed_dynamic_rows','pointer_alignment_bytes','disabled_specialization')
    projection_keys = ('k','n','weight_bits','activation_bits','variant','prepared_rows','continuous_strides',
                       'qweight_stride','scales_stride','qzeros_stride','pointer_alignment_bytes')
    return dict(**{key:table[key] for key in keys},
        prepared_projections=[{key:row[key] for key in projection_keys} for row in table['prepared_projections']])


def execution_gate(service, binding, source_hashes):
    launch = read(service/'launch.json')
    assert launch['recipe'] == binding['recipe']
    assert launch['model_weights_sha256'] == binding['model_weights_sha256']
    assert launch['model_config_sha256'] == binding['model_config_sha256']
    assert launch['sources_sha256'] == source_hashes
    assert launch['engine']['enable_mp_engine'] is True
    effective = read(service/'effective_inprocess_engine.json')
    assert effective['native_engine_observed']
    assert effective['engine_class'] == 'lmdeploy.pytorch.engine.engine.Engine'
    assert effective['executor_class'] == 'lmdeploy.pytorch.engine.executor.uni_executor.UniExecutor'
    assert effective['model_class'] == 'navigation_precision_repair_runtime.PrecisionRepairModel'
    config = effective['effective_engine_config']
    assert all(config[key] == value for key,value in ENGINE.items())
    assert config['enable_mp_engine'] is False and config['enable_metrics'] is False
    native = read(service/'execution_audit.json')
    assert native['first_native_forward_verified'] and native['native_awq_receipt']['verified']
    assert native['native_awq_receipt']['module_count'] == 144
    assert native['native_awq_receipt']['loaded_quantized_tensor_count'] == 756
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    repair = read(service/'repair_execution_audit.json')
    assert repair['extension'] and repair['native_forward'] and not repair['formal_online_autotune']
    assert repair['weight_bits'] == binding['recipe']['weight_bits'] and repair['activation_bits'] == binding['recipe']['activation_bits']
    assert len(repair['actual_extension_calls']) == 144 and set(repair['actual_extension_calls'].values()) == {1}
    table = repair['frozen_launch_table']
    assert table['frozen'] and table['cache_unchanged_since_freeze'] and table['private_cold_compile_guard_installed']
    assert table_contract(table) == table_contract(binding['frozen_launch_table']), 'Repaired kernel choices differ from accepted fourth-round100'
    return launch,effective,repair


def run_session(attempt, group, manifest, binding, args, source_hashes):
    # These archived helpers are unchanged and only run after the explicit GPU gate.
    import run_navigation_w4a8_opt_navigation_20261130 as old
    from navigation_repair_output_gate import inspect_answer
    fixed = old.fixed
    directory = attempt/('00_'+group)
    service = directory/'service'
    service.mkdir(parents=True)
    save(service/'request_plan.json',[dict(phase='input_warmup',sample=i,tokens=0,repeat=0) for i in (0,1)])
    session = dict(group=group,algorithm=group.split('_')[0],arm='original',label=group,
        service_entry=SERVICE,model_name='navigation-repair-'+group,
        env=dict(PROJECT2_LATENCY_EXECUTOR='uni',PROJECT2_LATENCY_PREFILL_INTERVAL='2',PROJECT2_LATENCY_INPROCESS='1'))
    command = [PYTHON,'-B','-u',str(ROOT/SERVICE),'--group',group,'--run-dir',str(service),'--port',str(args.base_port)]
    env = {key:value for key,value in os.environ.items() if not key.startswith('PROJECT2_')}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',LIBGL_ALWAYS_SOFTWARE='1')
    env['PATH'] = '/usr/lib/wsl/lib:'+env.get('PATH','')
    env.pop('DISPLAY',None)
    env.pop('CUDA_VISIBLE_DEVICES',None)
    save(directory/'command.json',dict(argv=command,session=session))
    save(directory/'legacy_repair_binding.json',binding)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',args.base_port))
    child = evaluator = None
    try:
        with (directory/'service_console.log').open('x') as console:
            child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
        save(directory/'ownership.json',dict(service_pid=child.pid,service_process_group=child.pid,
            controller_pid=os.getpid(),port=args.base_port,created_utc=utc()))
        deadline = time.monotonic()+args.startup_timeout
        while True:
            assert child.poll() is None, 'Service exited during startup'
            try:
                with fixed.OPENER.open(f'http://127.0.0.1:{args.base_port}/v1/models',timeout=3) as response:
                    assert json.load(response)['data'][0]['id'] == session['model_name']
                break
            except OSError:
                assert time.monotonic() < deadline, 'Service startup timeout'
                time.sleep(2)
        launch,effective,repair = execution_gate(service,binding,source_hashes)
        payloads = {sample:json.loads(fixed.prepare_input(1.,sample,'navigation')[-1]) for sample in (0,1)}
        smokes = []
        for sample in (0,1):
            row = fixed.request(args.base_port,session['model_name'],dict(phase='input_warmup',sample=sample,tokens=0,repeat=0),payloads,'nonstream',0.)
            gate = inspect_answer(row['response'])
            save(directory/f'natural_output_gate_{sample}.json',gate)
            assert gate['passed'], 'Natural-output shape smoke failed'
            smokes.append(row)
            save(directory/'input_warmups.json',smokes)
        for length in (701,2815):
            observed = read(service/f'input_{length}.json')
            assert {key:observed[key] for key in ('input_ids','pixel_values')} == binding['original_smoke_input_tensors'][str(length)], 'Model smoke input tensor identity differs'
        actual_manifest = dict(manifest,model=session['model_name'],dtype=f"W{launch['recipe']['weight_bits']}A{launch['recipe']['activation_bits']}",
            repair_recipe=launch['recipe'],new_system_session=session)
        save(directory/'case_manifest.json',actual_manifest)
        folder = directory/'navigation'
        evaluator_command = ['bash','scripts/run_habitat_task_python.sh','-u','checks/run_navigation_precision_diagnostic.py',
            '--policy','memory','--manifest',str(directory/'case_manifest.json'),'--output',str(folder),
            '--endpoint',f'http://127.0.0.1:{args.base_port}/v1']
        with (directory/'navigation_console.log').open('x') as console:
            evaluator = subprocess.Popen(evaluator_command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
        save(directory/'evaluator_ownership.json',dict(pid=evaluator.pid,process_group=evaluator.pid,argv=evaluator_command,created_utc=utc()))
        while evaluator.poll() is None:
            assert child.poll() is None, 'Service exited during navigation'
            time.sleep(3)
        assert evaluator.returncode == 0, 'Evaluator failed; partial attempt is preserved'
        tail = fixed.request(args.base_port,session['model_name'],dict(phase='flush',sample=0,tokens=0,repeat=0),payloads,'nonstream',0.)
        save(directory/'tail_request.json',tail)
        result = old.audit_navigation(folder,service,first_index=2)
        for index,row in enumerate(smokes):
            old.inspect_timing(service,index,row['usage'])
        phases = old.phase_summary(service,4,result['timing_end_exclusive'])
        assert phases['requests'] == result['actual_model_calls']
        assert phases['actual_decode_forwards'] == result['stage_summary']['actual_decode_forwards']
        execution_gate(service,binding,source_hashes)
        result.update(group=group,session=session,directory=directory.relative_to(attempt).as_posix(),
            engine=launch['engine'],effective_execution=effective,recipe=launch['recipe'],
            model_weights_sha256=launch['model_weights_sha256'],model_config_sha256=launch['model_config_sha256'],
            source_sha256=launch['sources_sha256'],legacy_repair_binding=binding,repair_execution_audit=repair,
            phase_summary=phases,trajectory_evidence=old.navigation.trajectory_evidence(folder,manifest['episodes']),
            timing_navigation_first_actual_request=4,passed_stability=result['error_count'] == 0 and not result['warmup_errors'],
            gpu_samples_sha256=digest(folder/'gpu_samples.csv'),memory_sampling_target_ms=200,
            memory_scope='Whole-card peak during original evaluator lifetime, including its two warmups and environment setup; excludes service startup, shape smokes and final flush.',
            quality_scope='Fixed original100 checkpoint; retain unsuccessful cases and recognized output-quality failures in denominator.',
            phase_scope='CUDA event intervals per real navigation request. Model prefill includes vision/language; decode divides by actual graph forwards, not returned tokens.',
            new_experiment_phase='stage2',additional_int8_weight_cache_mib=0)
        save(directory/'result.json',result)
        return result
    finally:
        fixed.stop_owned(evaluator)
        fixed.stop_owned(child)
        save(directory/'cleanup.json',dict(completed_utc=utc(),service_pid=child.pid if child else None,evaluator_pid=evaluator.pid if evaluator else None))


def execute(protocol,args):
    accepted = []
    for group_index,group in enumerate(protocol['groups']):
        binding = protocol['legacy_bindings'][group]
        source_hashes = expected_sources(binding)
        for chunk in protocol['chunks']:
            unchanged(protocol['frozen_sources_sha256'])
            base = RUN/'stage2'/group/f"chunk{chunk['index']:02d}"
            pointer = base/'accepted.json'
            if pointer.exists():
                record = read(pointer)
                path = (ROOT/record['result_relative_to_root']).resolve()
                assert path.is_relative_to(base.resolve()), 'Accepted result points outside its owned checkpoint'
                assert digest(path) == record['sha256']
                result = read(path)
                assert result['status'] == 'complete' and result['case_count'] == 20 and result['group'] == group
                assert result['session']['group'] == group and result['session']['service_entry'] == SERVICE
                expected_ids = set(zip(chunk['value']['episodes'],chunk['value']['trajectory_ids']))
                assert {(e['episode_id'],e['trajectory_id']) for e in result['episodes']} == expected_ids
                assert result['source_sha256'] == source_hashes and result['recipe'] == binding['recipe']
                assert result['model_weights_sha256'] == binding['model_weights_sha256']
                assert result['model_config_sha256'] == binding['model_config_sha256']
                assert result['timing_start'] == 2 and result['timing_navigation_first_actual_request'] == 4
                accepted.append(record)
                continue
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip(), 'GPU occupied by another process'
            base.mkdir(parents=True,exist_ok=True)
            attempt_no = max([int(p.name[7:]) for p in base.glob('attempt[0-9][0-9]')]+[0])+1
            attempt = base/f'attempt{attempt_no:02d}'
            attempt.mkdir()
            session_args = copy.copy(args)
            session_args.base_port = args.base_port + group_index*5 + chunk['index']-1 + 32*(attempt_no-1)
            assert 1024 <= session_args.base_port < 65536, 'Attempt-specific port is outside TCP range'
            current = dict(status='running',phase='stage2',group=group,chunk=chunk['index'],
                current_attempt=rel(attempt),accepted_checkpoints=len(accepted),accepted_new_cases=20*len(accepted),
                controller_pid=os.getpid(),port=session_args.base_port,updated_utc=utc())
            save(RUN/'stage2_status.json',current)
            save(attempt/'status.json',current)
            print('CHECKPOINT_START',group,chunk['index'],rel(attempt),flush=True)
            try:
                result = run_session(attempt,group,chunk['value'],binding,session_args,source_hashes)
                result['same100_chunk'] = chunk['index']
                result_path = attempt/result['directory']/'result.json'
                save(result_path,result)
                assert result['case_count'] == 20 and result['infrastructure_errors'] == 0 and not result['warmup_errors']
                # Model-quality failures are measured outcomes and never trigger success-filtered reruns.
                assert set(e['episode_id'] for e in result['episodes']) == set(chunk['value']['episodes'])
                unchanged(protocol['frozen_sources_sha256'])
                record = dict(result_relative_to_root=rel(result_path),sha256=digest(result_path),
                    completed_utc=utc(),episode_ids=chunk['value']['episodes'])
                save(pointer,record)
                accepted.append(record)
                save(attempt/'status.json',dict(status='complete',completed_utc=utc(),quality_errors_retained=result['error_count']))
                save(RUN/'stage2_completed.json',accepted)
                print('CHECKPOINT_COMPLETE',group,chunk['index'],result['success_count'],flush=True)
            except BaseException as error:
                save(attempt/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
                raise
    save(RUN/'stage2_status.json',dict(status='execution_complete_pending_aggregation',accepted_checkpoints=len(accepted),accepted_new_cases=20*len(accepted),completed_utc=utc()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--check-only',action='store_true')
    parser.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    parser.add_argument('--stage1-report',type=Path,default=STAGE1_REPORT)
    parser.add_argument('--base-port',type=int,default=25140)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    args = parser.parse_args()
    assert len(set(args.groups)) == len(args.groups) and 1024 <= args.base_port <= 65536-5*len(args.groups)
    protocol = plan(args.groups)
    if not args.execute:
        result = dict(status='cpu_checked',gpu_started=False,groups=list(args.groups),
            checkpoints=5*len(args.groups),planned_new_evaluations=100*len(args.groups),
            repaired_recipe_hashes_bound=True,large_weight_sha_deferred_to_service_start=True,
            first_attempt_ports=[args.base_port+index for index in range(5*len(args.groups))],retry_port_stride=32,
            stage1_report_required_for_execution=rel(args.stage1_report),stage1_complete=args.stage1_report.exists() and read(args.stage1_report).get('status') == 'complete')
        save(RUN/'stage2_preflight.json',result)
        print(json.dumps(result,ensure_ascii=False))
        return
    stage1 = stage1_gate(args.stage1_report.resolve())
    def terminate_owned(signum, frame):
        raise KeyboardInterrupt('Owned stage2 controller received termination signal')
    signal.signal(signal.SIGTERM,terminate_owned)
    import fcntl
    locks = []
    owns_run = False
    try:
        for name in LOCKS:
            handle = (ROOT/name).open('a+')
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(handle)
        owns_run = True
        prepare(protocol,stage1)
        save(RUN/'stage2_ownership.json',dict(controller_pid=os.getpid(),process_group=os.getpgrp(),started_utc=utc(),locks=list(LOCKS)))
        execute(protocol,args)
    except BaseException as error:
        if owns_run:
            save(RUN/'stage2_failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
            save(RUN/'stage2_status.json',dict(status='failed',error=repr(error),updated_utc=utc()))
        raise
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle,fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    main()
