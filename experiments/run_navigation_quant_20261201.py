"""Independent, resumable same100 extension; archived services remain frozen.

Stage 1 reuses the accepted same20 and runs its exact complement in 20-case
checkpoints. Only --execute starts GPU work. All GPU processes are owned by
the archived session runner, which cleans up only its own subprocess groups.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

import run_navigation_w4a8_opt_navigation_20261130 as old
from navigation_stage2_common import ROOT, read, digest

RUN = ROOT / 'logs/navigation_quant_20261201'
OLD = ROOT / 'logs/navigation_w4a8_opt_20261130/navigation20_v1'
DATA = ROOT / 'data/baseline/navigation_quant_20261201'
LOCKS = ('tmp/navigation_repair_gpu.lock', 'logs/navigation_latency_study_20261120.lock')
utc = old.utc


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def unchanged(hashes):
    for name, expected in hashes.items():
        assert digest(ROOT/name) == expected, 'Frozen source changed: '+name


def make_plan():
    protocol = read(OLD/'protocol.json')
    unchanged(protocol['source_sha256'])
    reference = read(ROOT/'data/baseline/navigation_repair_20261112/original100.json')
    twenty = old.navigation.verify_manifest(ROOT/old.MANIFEST)
    remaining = read(ROOT/'data/baseline/navigation_repair_20261112/remaining80.json')
    identities = lambda m: list(zip(map(str, m['episodes']), map(str, m['trajectory_ids'])))
    full, reused, extra = map(identities, (reference, twenty, remaining))
    assert len(full) == len(set(full)) == 100 and len(reused) == 20 and len(extra) == 80
    assert set(reused).isdisjoint(extra) and set(reused+extra) == set(full)
    assert [item for item in full if item not in reused] == extra
    chunks = []
    for n, start in enumerate(range(0, 80, 20), 1):
        manifest = copy.deepcopy(remaining)
        manifest.update(episodes=remaining['episodes'][start:start+20],
                        trajectory_ids=remaining['trajectory_ids'][start:start+20],
                        selection='Outcome-independent consecutive chunk of historical frozen remaining80; chunk %d/4' % n,
                        scope='20261201 same100 extension, excluding all reused same20')
        path = DATA/f'extension_chunk{n:02d}.json'
        if path.exists():
            assert read(path) == manifest
        else:
            save(path, manifest)
        old.navigation.verify_manifest(path)
        chunks.append(dict(index=n, manifest=rel(path), manifest_sha256=digest(path), episodes=list(map(str,manifest['episodes']))))
    sessions = protocol['sessions']
    assert [s['label'] for s in sessions] == ['awq_old_w4a8', 'awq_candidate', 'gptq_old_w4a8', 'gptq_candidate']
    studies = [ROOT/'logs/navigation_w4a8_opt_20261130/fixed_expanded_v1',
               ROOT/'logs/navigation_w4a8_opt_20261130/fixed_gptq_reverse_v2']
    evidence = [old.fixed_evidence(studies, s) for s in sessions]
    return dict(created_utc=utc(), task='项目2.9-量化优化', case_count=100,
                historical_same20=rel(OLD), historical_protocol_sha256=digest(OLD/'protocol.json'),
                reused_per_group=20, new_per_group=80, planned_new_evaluations=320,
                roster_identity=[list(pair) for pair in full], chunks=chunks, sessions=sessions, fixed_evidence=evidence,
                frozen_source_sha256=protocol['source_sha256'], common_engine=old.matched.ENGINE,
                phase_order=['stage1_w4a8_four_groups', 'stage2_nine_precision_groups'],
                metadata_only_wrapper='Archived run_session is reused; only new scope descriptions are corrected.',
                memory_scope='Per-chunk original evaluator lifetime, including its two warmups and environment setup; excludes service startup, shape smokes, final flush. Whole-card 200ms samples.',
                resume_policy='Only accepted completed checkpoints are reused. Failed attempt directories remain immutable and excluded; reruns use a new attempt directory.')


def prepare():
    plan = make_plan()
    target = RUN/'protocol.json'
    if target.exists():
        existing = read(target)
        assert {k:v for k,v in existing.items() if k != 'created_utc'} == {k:v for k,v in plan.items() if k != 'created_utc'}
        plan = existing
    else:
        save(target, plan)
        paths = dict(plan['frozen_source_sha256'])
        paths[rel(Path(__file__).resolve())] = digest(Path(__file__))
        for source, sha in paths.items():
            target = RUN/'source_snapshot'/source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/source, target)
            assert digest(target) == sha
        save(RUN/'controller_source_sha256.json', paths)
    controller_sha = digest(Path(__file__))
    controller_snapshot = RUN/'controller_revisions'/f'{controller_sha}.py'
    if not controller_snapshot.exists():
        controller_snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__), controller_snapshot)
    save(RUN/'preflight.json', dict(checked_utc=utc(), status='cpu_checked', controller_sha256=controller_sha,
        protocol_sha256=digest(RUN/'protocol.json'), gpu_started=False, checkpoints=16,
        model_python=old.fixed.PYTHON, habitat_launcher='scripts/run_habitat_task_python.sh'))
    return plan


def scoped_save(path, value):
    """Change descriptive metadata only, without modifying any frozen source."""
    value = copy.deepcopy(value)
    if Path(path).name == 'case_manifest.json':
        value['scope'] = '20261201 same100 extension checkpoint; same frozen weights, policy and system configuration as accepted 20261130 same20'
    if Path(path).name == 'result.json' and isinstance(value, dict):
        value['quality_scope'] = 'Independent extension checkpoint; combine raw requests with audited old20 only after exact same100 identity checks'
    save(path, value)


def execute_stage1(plan, args):
    # Complete read-only reuse audit is a prerequisite, not a label-based reuse.
    audit_path = ROOT/'reports/navigation_w4a8_reuse_audit_20261201.json'
    assert audit_path.is_file(), 'Awaiting completed historical reuse audit'
    audit = read(audit_path)
    assert audit.get('passed') is True or audit.get('status') in ('passed','verified','complete'), 'Historical reuse audit not passed'
    old.save = scoped_save
    accepted = []
    for session_number, (session, evidence) in enumerate(zip(plan['sessions'], plan['fixed_evidence'])):
        for chunk in plan['chunks']:
            unchanged(plan['frozen_source_sha256'])
            if session.get('selection'):
                assert digest(ROOT/session['selection']) == session['selection_sha256'], 'Frozen candidate table changed'
            base = RUN/'stage1'/session['label']/f"chunk{chunk['index']:02d}"
            pointer = base/'accepted.json'
            if pointer.exists():
                record = read(pointer)
                path = ROOT/record['result_relative_to_root']
                assert digest(path) == record['sha256']
                result = read(path)
                assert result['status'] == 'complete' and result['case_count'] == 20
                assert path.resolve().is_relative_to(base.resolve())
                assert result['session'] == session
                assert result['source_sha256'] == evidence['source_sha256']
                assert result['model_weights_sha256'] == evidence['model_weights_sha256']
                expected_manifest = read(ROOT/chunk['manifest'])
                expected_identity = dict(zip(map(str, expected_manifest['episodes']), map(str, expected_manifest['trajectory_ids'])))
                assert {str(e['episode_id']):str(e['trajectory_id']) for e in result['episodes']} == expected_identity
                assert set(e['episode_id'] for e in result['episodes']) == set(chunk['episodes'])
                accepted.append(record)
                continue
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip(), 'GPU occupied by another compute process'
            base.mkdir(parents=True, exist_ok=True)
            attempt_no = max([int(p.name[7:]) for p in base.glob('attempt[0-9][0-9]')]+[0])+1
            attempt = base/f'attempt{attempt_no:02d}'
            attempt.mkdir()
            current = dict(status='running', phase='stage1', session=session['label'], chunk=chunk['index'],
                           accepted_checkpoints=len(accepted), accepted_new_cases=20*len(accepted),
                           current_attempt=rel(attempt), controller_pid=os.getpid(), updated_utc=utc())
            save(RUN/'status.json', current)
            save(attempt/'status.json', current)
            print('CHECKPOINT_START',session['label'],chunk['index'],rel(attempt),flush=True)
            try:
                manifest = read(ROOT/chunk['manifest'])
                assert digest(ROOT/chunk['manifest']) == chunk['manifest_sha256']
                session_args = copy.copy(args)
                session_args.base_port = args.base_port + 4*session_number + chunk['index']-1 + 32*(attempt_no-1)
                assert 1024 <= session_args.base_port < 65536
                result = old.run_session(attempt, 0, session, manifest, evidence, session_args)
                result['quality_scope'] = 'Same100 extension checkpoint; full100 quality not inferred before aggregation'
                result['new_experiment_phase'] = 'stage1'
                result['extension_chunk'] = chunk['index']
                result_path = attempt/result['directory']/'result.json'
                save(result_path, result)
                # Valid quality failures are outcomes, never a reason to choose a rerun.
                assert result['status'] == 'complete' and result['case_count'] == 20
                assert result.get('infrastructure_errors', 0) == 0
                assert set(e['episode_id'] for e in result['episodes']) == set(chunk['episodes'])
                unchanged(plan['frozen_source_sha256'])
                if session.get('selection'):
                    launch = read(result_path.parent/'service/launch.json')
                    assert launch['selection_sha256'] == session['selection_sha256']
                    assert digest(ROOT/session['selection']) == session['selection_sha256']
                record = dict(result_relative_to_root=rel(result_path),sha256=digest(result_path),
                              completed_utc=utc(),episode_ids=chunk['episodes'])
                save(pointer,record)
                accepted.append(record)
                save(attempt/'status.json',dict(status='complete',completed_utc=utc()))
                save(RUN/'stage1_completed.json',accepted)
                print('CHECKPOINT_COMPLETE',session['label'],chunk['index'],result['success_count'],flush=True)
            except BaseException as error:
                save(attempt/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
                raise
    save(RUN/'stage1_status.json',dict(status='execution_complete_pending_aggregation',accepted_checkpoints=len(accepted),completed_utc=utc()))
    save(RUN/'status.json',dict(status='stage1_execution_complete',updated_utc=utc(),accepted_new_cases=320))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--base-port', type=int, default=25040)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    args = parser.parse_args()
    plan = prepare()
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',new_evaluations=320,checkpoints=16,protocol=rel(RUN/'protocol.json'))))
        return
    locks = []
    acquired = False
    try:
        for name in LOCKS:
            handle = (ROOT/name).open('a+')
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(handle)
        acquired = True
        def interrupt_owned(signum, frame):
            raise KeyboardInterrupt('Owned controller received signal %d' % signum)
        signal.signal(signal.SIGTERM, interrupt_owned)
        save(RUN/'ownership.json',dict(controller_pid=os.getpid(),process_group=os.getpgrp(),started_utc=utc(),locks=list(LOCKS)))
        execute_stage1(plan,args)
    except BaseException as error:
        if acquired:
            save(RUN/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
            save(RUN/'status.json',dict(status='failed',error=repr(error),updated_utc=utc()))
        raise
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle,fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    main()
