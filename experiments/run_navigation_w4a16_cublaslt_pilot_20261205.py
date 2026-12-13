"""Evaluate the frozen cuBLASLt language candidate on the same four pilot cases."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import traceback

import run_navigation_w4a16_latency_20261205 as base
import run_navigation_w4a16_latency_next_20261205 as front
from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop


ENTRY = ROOT / 'checks/serve_navigation_w4a16_cublaslt_20261205.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('lt', 'lt_cache_fast'), required=True)
    parser.add_argument('--stage', choices=('pilot4',), default='pilot4')
    parser.add_argument('--algorithms', nargs='+', choices=('awq', 'gptq'), default=['awq', 'gptq'])
    parser.add_argument('--base-port', type=int, default=26660)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--revision', type=int, default=1)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    assert args.revision >= 1 and len(args.algorithms) == len(set(args.algorithms))
    import serve_navigation_w4a16_cublaslt_20261205 as candidate
    from audit_w4a16_cublaslt_20261205 import audit_lt
    # Bind existing validators to this independent service in the controller's process only.
    front.ENTRY = base.ENTRY = ENTRY
    report, windows, sources, signature = front.plan(args, candidate)
    assert len(windows) == 1 and len(windows[0]['episodes']) == 4
    manifest = windows[0]
    frozen = signature['sha256']
    frozen[base.rel(Path(__file__).resolve())] = digest(Path(__file__).resolve())
    audit_source = 'checks/audit_w4a16_cublaslt_20261205.py'
    frozen[audit_source] = digest(ROOT / audit_source)
    run = base.RUN / f"pilot4_{args.variant}_{'_'.join(args.algorithms)}_v{args.revision}"
    if not args.execute:
        print(dict(status='cpu_verified', run=base.rel(run), variant=args.variant, cases=4, gpu_started=False))
        return
    signal.signal(signal.SIGTERM, stop)
    with ExitStack() as locks:
        for name in LOCKS:
            handle = locks.enter_context((ROOT / name).open('a+'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.mkdir(exist_ok=True, parents=True)
        protocol = run / 'protocol.json'
        if protocol.exists():
            assert read(protocol) == signature, 'Changed cuBLASLt pilot protocol; use new revision'
        else:
            save(protocol, signature)
        snapshot = run / 'source_snapshot'
        for name in frozen:
            dest = snapshot / name
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, dest)
        front.check_hashes(frozen, snapshot)
        save(run / 'ownership.json', dict(pid=os.getpid(), locks=LOCKS, started_utc=base.utc()))
        receipts = []
        for k, alg in enumerate(args.algorithms):
            folder = run / alg / 'chunk01'
            accepted = folder / 'accepted.json'
            if accepted.exists():
                rec = read(accepted)
                path = (ROOT / rec['result_relative_to_root']).resolve()
                assert path.is_relative_to(folder.resolve()) and digest(path) == rec['sha256']
                assert rec['episode_ids'] == manifest['episodes'] and rec['algorithm'] == alg and rec['variant'] == args.variant
                front.check_hashes(rec['supplemental_audits'])
                receipts.append(rec)
                continue
            front.check_hashes(frozen)
            occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                                '--format=csv,noheader'], text=True).strip()
            assert not occupied, occupied
            assert shutil.disk_usage(ROOT).free >= 3 * 1024**3
            folder.mkdir(exist_ok=True, parents=True)
            num = 1 + max((int(p.name[7:]) for p in folder.glob('attempt*') if p.name[7:].isdigit()), default=0)
            attempt = folder / f'attempt{num:02d}'
            attempt.mkdir()
            status = dict(status='running', pid=os.getpid(), algorithm=alg, variant=args.variant, stage='pilot4',
                          chunk=1, started_utc=base.utc(), current_attempt=base.rel(attempt), complete_windows=len(receipts))
            save(run / 'status.json', status)
            print('START', alg, args.variant, base.rel(attempt), flush=True)
            try:
                port = args.base_port + k + (num - 1) * 32
                assert 1024 <= port <= 65535
                path, result = base.run_window(attempt, 1, manifest, alg, args.variant, report['groups'][alg + '_w4a16'],
                                               sources, args, port)
                assert result['case_count'] == 4
                directory = path.parent
                extra = candidate.extra_source_hashes(args.variant)
                launch = read(directory / 'service/launch.json')
                assert launch['variant'] == args.variant and launch['extra_sources_sha256'] == extra
                front.check_hashes(extra, directory / 'service/source_snapshot')
                evidence = [directory / 'cublaslt_audit.json']
                save(evidence[0], audit_lt(directory, result))
                if args.variant == 'lt_cache_fast':
                    front.extra_audits(directory, result, args.variant, extra)
                    evidence.extend([directory / 'cache_audit.json', directory / 'fast_pixels_audit.json'])
                front.check_hashes(frozen)
                rec = dict(algorithm=alg, variant=args.variant, episode_ids=manifest['episodes'],
                           result_relative_to_root=base.rel(path), sha256=digest(path),
                           supplemental_audits={base.rel(p): digest(p) for p in evidence})
                save(accepted, rec)
                receipts.append(rec)
                save(run / 'completed.json', receipts)
                print('COMPLETE', alg, args.variant, result['success_count'], flush=True)
            except BaseException as exc:
                status.update(status='failed', error=repr(exc), traceback=traceback.format_exc(), updated_utc=base.utc())
                save(attempt / 'failure.json', status)
                save(run / 'status.json', status)
                raise
        save(run / 'result.json', dict(status='complete', windows=receipts, completed_utc=base.utc()))
        save(run / 'status.json', dict(status='complete', completed_windows=len(receipts), completed_utc=base.utc()))


if __name__ == '__main__':
    main()
