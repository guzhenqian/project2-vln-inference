"""Fresh serial expanded-W4A8 baseline for authorized 20261204 research.

Uses the frozen original session runner, source/weight/effective receipts and
natural navigation policy. Only new experiment descriptions are changed.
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
import traceback

import run_navigation_w4a8_opt_navigation_20261130 as old
from navigation_stage2_common import ROOT, read, digest

BASE = ROOT/'logs/navigation_w4a8_vision_reuse_20261204'
ORIGINAL = ROOT/'logs/navigation_w4a8_opt_20261130/navigation20_v1'
LOCKS = ('tmp/navigation_repair_gpu.lock', 'logs/navigation_latency_study_20261120.lock')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def scoped_save(path, value):
    value = copy.deepcopy(value)
    if Path(path).name == 'case_manifest.json':
        value['scope'] = '20261204 fresh expanded W4A8 control, no vision cache; frozen outcome-independent roster'
    if Path(path).name == 'result.json' and isinstance(value, dict):
        value['quality_scope'] = '20261204 fresh expanded W4A8 control; natural navigation and same frozen cases, no vision cache'
    save(path, value)


def stop(signum, frame):
    raise KeyboardInterrupt('Controller signal '+str(signum))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='logs/navigation_w4a8_vision_reuse_20261204/baseline4_v1')
    p.add_argument('--groups', nargs='+', choices=['awq','gptq'], default=['awq','gptq'])
    p.add_argument('--count', type=int, default=4)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--base-port', type=int, default=25140)
    p.add_argument('--startup-timeout', type=int, default=1200)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    run = old.project_path(args.output)
    assert run.is_relative_to(BASE) and not run.exists()
    assert 1 <= args.count <= 20 and 0 <= args.offset <= 20-args.count
    protocol = read(ORIGINAL/'protocol.json')
    for name, expected in protocol['source_sha256'].items():
        assert digest(ROOT/name) == expected, 'Frozen source changed: '+name
    original = old.navigation.verify_manifest(ROOT/old.MANIFEST)
    manifest = copy.deepcopy(original)
    manifest.update(episodes=original['episodes'][args.offset:args.offset+args.count],
        trajectory_ids=original['trajectory_ids'][args.offset:args.offset+args.count],
        selection='Consecutive frozen subset20 positions %d..%d selected before new outcomes' % (args.offset,args.offset+args.count-1),
        scope='20261204 expanded W4A8 baseline; no vision cache or token compression')
    sessions = [s for algorithm in args.groups for s in protocol['sessions']
                if s['algorithm'] == algorithm and s['arm'] == 'candidate']
    studies = [ROOT/'logs/navigation_w4a8_opt_20261130/fixed_expanded_v1',
               ROOT/'logs/navigation_w4a8_opt_20261130/fixed_gptq_reverse_v2']
    evidence = [old.fixed_evidence(studies,s) for s in sessions]
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,episodes=manifest['episodes'],sessions=sessions),ensure_ascii=False))
        return
    locks=[]; completed=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+'); locks.append(h)
            fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute, 'Other GPU compute is active: '+compute
        assert shutil.disk_usage(ROOT).free >= 10*1024**3, 'Insufficient free disk'
        run.mkdir(parents=True)
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),lock_paths=list(LOCKS)))
        save(run/'manifest.json',manifest)
        old.navigation.verify_manifest(run/'manifest.json')
        sources=dict(protocol['source_sha256'])
        sources[Path(__file__).resolve().relative_to(ROOT).as_posix()]=digest(Path(__file__))
        for name,sha in sources.items():
            dst=run/'source_snapshot'/name; dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dst); assert digest(dst)==sha
        save(run/'protocol.json',dict(created_utc=old.utc(),case_count=args.count,episodes=manifest['episodes'],
            sessions=sessions,source_sha256=sources,evidence=evidence,roster_sha256=digest(run/'manifest.json'),
            purpose='Fresh paired controls for cache/kernel research. No optimization acceptance is implied.',
            gpu_order=[s['algorithm'] for s in sessions],memory_window='Unchanged evaluator lifetime, two warmups included, shape smokes/startup/flush excluded; whole-card 200ms sampling',
            timing_window='Only actual model requests, original natural EOS and policy; means include respective prefill/decode logits in subsequent analysis'))
        old.save=scoped_save
        signal.signal(signal.SIGTERM,stop)
        for number,(session,binding) in enumerate(zip(sessions,evidence)):
            save(run/'status.json',dict(status='running',current=session['algorithm'],completed=len(completed),updated_utc=old.utc()))
            result=old.run_session(run,number,session,manifest,binding,args)
            completed.append(result)
            save(run/'completed.json',completed)
            for name,sha in sources.items():
                assert digest(ROOT/name)==sha,'Source changed during run: '+name
        save(run/'result.json',dict(status='complete',sessions=completed,completed_utc=old.utc(),case_count_per_group=args.count))
        save(run/'status.json',dict(status='complete',completed=len(completed),updated_utc=old.utc()))
        print(json.dumps(dict(status='complete',run=str(run),sessions=len(completed),case_count=args.count),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(completed),updated_utc=old.utc()))
        raise
    finally:
        for h in reversed(locks):
            fcntl.flock(h,fcntl.LOCK_UN); h.close()


if __name__=='__main__':
    main()
