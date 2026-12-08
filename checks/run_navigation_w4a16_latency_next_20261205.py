"""Run additional W4A16 candidates against the fixed pilot or 100-case roster."""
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
from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop


ENTRY = ROOT / 'checks/serve_navigation_w4a16_latency_next_20261205.py'
ORIGINAL_PROTOCOL = base.RUN / 'pilot4_baseline_awq_gptq_v1/protocol.json'
VARIANTS = ('cache_fast', 'cache_wide_fast', 'visual_miss', 'visual_miss_fast', 'visual_miss_wide_fast')


def check_hashes(expected, directory=ROOT):
    for name, value in expected.items():
        path = (directory / name).resolve()
        assert path.is_relative_to(directory.resolve()) and digest(path) == value, name


def plan(args, service):
    report, windows = base.plan(args.stage)
    original = read(ORIGINAL_PROTOCOL)
    assert original['stage'] == 'pilot4' and original['variant'] == 'baseline'
    frozen = dict(original['sha256'])
    sources = service.source_hashes(args.variant)
    for paths in ({'checks/' + k: v for k, v in sources.items()}, service.extra_source_hashes(args.variant)):
        for key, value in paths.items():
            assert key not in frozen or frozen[key] == value, key
            frozen[key] = value
    sources_to_record = [Path(__file__).resolve(), ENTRY, ORIGINAL_PROTOCOL]
    if args.variant.startswith('visual_miss'):
        sources_to_record.append(ROOT / 'checks/audit_navigation_w4a8_gm_gpu64_jpeg_v2_20261204.py')
        sources_to_record.append(ROOT / 'checks/run_navigation_w4a8_gm_gpu64_jpeg_next_20261204.py')
        if 'wide' in args.variant:
            sources_to_record.append(ROOT / 'checks/audit_w4a16_visual_wide_20261205.py')
    for path in sources_to_record:
        frozen[base.rel(path)] = digest(path)
    check_hashes(frozen)
    signature = dict(stage=args.stage, variant=args.variant, revision=args.revision,
                     algorithms=args.algorithms, windows=[m['episodes'] for m in windows],
                     sha256=frozen, baseline=base.rel(base.REPORT), baseline_sha256=digest(base.REPORT),
                     roster=base.rel(base.REGISTER), roster_sha256=digest(base.REGISTER),
                     reuse_audit=base.rel(base.OUT), reuse_audit_sha256=digest(base.OUT))
    return report, windows, sources, signature


def audit_fast_pixels(directory, result):
    service = directory / 'service'
    launch = read(service / 'launch.json')
    gate = read(service / 'fast_pixel_gate.json')
    assert gate['exact'] and gate['natural_native_comparisons'] == 11
    assert gate['config'] == launch['fast_pixel_contract']
    total = 0
    per_request = []
    for i in range(4, result['timing_end_exclusive']):
        receipt = service / f'fast_pixel_request_{i:04d}.json'
        row = read(receipt)
        jpeg = read(service / f'jpeg_preprocess_{i:04d}.json')
        jpeg_contract = launch['jpeg_preprocess_contract']
        assert 0 <= jpeg['prepared_slots'] <= jpeg_contract['slots']
        assert 0 <= jpeg['prepared_bytes'] <= jpeg_contract['max_preprocess_bytes']
        assert 0 <= jpeg['decoded_cache_bytes'] <= jpeg_contract['slots'] * 640 * 480 * 4
        assert row['index'] == jpeg['index'] == i and row['gates_seen'] == 11
        assert row['packed_images'] == jpeg['slots'] - jpeg['prepared_hits']
        assert row['native_fallback'] == 0 and row['packing_ms'] >= 0
        total += row['packed_images']
        per_request.append(dict(source=base.rel(receipt), sha256=digest(receipt),
                                packed_images=row['packed_images'], packing_ms=row['packing_ms']))
    assert len(per_request) == result['actual_model_calls'] and total > 0
    return dict(gate=gate, actual_packed_images=total, formal_request_receipts=per_request)


def extra_audits(directory, result, variant, extra_sources):
    launch = read(directory / 'service/launch.json')
    assert launch['variant'] == variant
    assert launch['extra_sources_sha256'] == extra_sources
    check_hashes(extra_sources, directory / 'service/source_snapshot')
    if variant.startswith('visual_miss'):
        if 'wide' in variant:
            from audit_w4a16_visual_wide_20261205 import audit_wide_cache as cache_audit
        else:
            from audit_navigation_w4a8_gm_gpu64_jpeg_v2_20261204 import cache_audit
        from navigation_w4a16_visual_miss_20261205 import audit_visual_miss
        visual = audit_visual_miss(directory, result)
        save(directory / 'visual_miss_audit.json', visual)
    else:
        from run_navigation_w4a8_gm_selective_jpeg_next_20261204 import cache_audit
    cache = cache_audit(directory, result)
    for entry in cache['formal_request_receipts']:
        del entry['receipt']
    save(directory / 'cache_audit.json', cache)
    if variant.endswith('fast'):
        save(directory / 'fast_pixels_audit.json', audit_fast_pixels(directory, result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('pilot4', 'same100'), default='pilot4')
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--algorithms', nargs='+', choices=('awq', 'gptq'), default=['awq', 'gptq'])
    parser.add_argument('--base-port', type=int, default=26540)
    parser.add_argument('--revision', type=int, default=1)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    assert args.revision >= 1 and len(args.algorithms) == len(set(args.algorithms))
    import serve_navigation_w4a16_latency_next_20261205 as candidate
    report, windows, sources, signature = plan(args, candidate)
    run = base.RUN / f"{args.stage}_{args.variant}_{'_'.join(args.algorithms)}_v{args.revision}"
    if not args.execute:
        print(dict(status='cpu_verified', run=base.rel(run), frozen_sources=len(signature['sha256']),
                   case_count=sum(len(m['episodes']) for m in windows), gpu_started=False))
        return

    # The shared evaluator constructs the subprocess command from this module global.
    # Each controller is a separate process. All other evaluation settings are shared.
    base.ENTRY = ENTRY
    pause_requested = False

    def pause(signum, frame):
        nonlocal pause_requested
        pause_requested = True

    signal.signal(signal.SIGUSR1, pause)
    signal.signal(signal.SIGTERM, stop)
    with ExitStack() as locks:
        for name in LOCKS:
            handle = locks.enter_context((ROOT / name).open('a+'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.mkdir(exist_ok=True, parents=True)
        protocol = run / 'protocol.json'
        if protocol.exists():
            assert read(protocol) == signature, 'Changed protocol; choose a new revision'
        else:
            save(protocol, signature)
        save(run / 'ownership.json', dict(pid=os.getpid(), locks=LOCKS, started_utc=base.utc()))
        snapshot = run / 'source_snapshot'
        for name in signature['sha256']:
            dest = snapshot / name
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, dest)
        check_hashes(signature['sha256'], snapshot)
        receipts = []
        for j, manifest in enumerate(windows, 1):
            for k, alg in enumerate(args.algorithms):
                folder = run / alg / f'chunk{j:02d}'
                accepted = folder / 'accepted.json'
                if accepted.exists():
                    receipt = read(accepted)
                    path = (ROOT / receipt['result_relative_to_root']).resolve()
                    assert path.is_relative_to(folder.resolve()) and digest(path) == receipt['sha256']
                    assert receipt['episode_ids'] == manifest['episodes'] and receipt['algorithm'] == alg
                    assert receipt['variant'] == args.variant
                    check_hashes(receipt['supplemental_audits'])
                    receipts.append(receipt)
                    continue
                if pause_requested:
                    save(run / 'status.json', dict(status='paused', completed_windows=len(receipts),
                                                   updated_utc=base.utc()))
                    return
                check_hashes(signature['sha256'])
                occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                                    '--format=csv,noheader'], text=True).strip()
                assert not occupied, 'GPU compute processes: ' + occupied
                assert shutil.disk_usage(ROOT).free >= 3 * 1024**3
                folder.mkdir(exist_ok=True, parents=True)
                num = 1 + max((int(p.name[7:]) for p in folder.glob('attempt*') if p.name[7:].isdigit()), default=0)
                attempt = folder / f'attempt{num:02d}'
                attempt.mkdir()
                status = dict(status='running', pid=os.getpid(), started_utc=base.utc(), algorithm=alg,
                              stage=args.stage, variant=args.variant, chunk=j, current_attempt=base.rel(attempt),
                              complete_windows=len(receipts))
                save(run / 'status.json', status)
                print('START', alg, args.variant, j, base.rel(attempt), flush=True)
                try:
                    port = args.base_port + (j - 1) * 2 + k + (num - 1) * 32
                    assert 1024 <= port <= 65535
                    cfg = report['groups'][alg + '_w4a16']
                    path, result = base.run_window(attempt, j, manifest, alg, args.variant, cfg, sources, args, port)
                    assert result['case_count'] == len(manifest['episodes'])
                    extra_audits(path.parent, result, args.variant, candidate.extra_source_hashes(args.variant))
                    check_hashes(signature['sha256'])
                    audit_paths = [path.parent / 'cache_audit.json']
                    if args.variant.startswith('visual_miss'):
                        audit_paths.append(path.parent / 'visual_miss_audit.json')
                    if args.variant.endswith('fast'):
                        audit_paths.append(path.parent / 'fast_pixels_audit.json')
                    receipt = dict(algorithm=alg, variant=args.variant, episode_ids=manifest['episodes'],
                                   result_relative_to_root=base.rel(path), sha256=digest(path),
                                   supplemental_audits={base.rel(p): digest(p) for p in audit_paths})
                    save(accepted, receipt)
                    receipts.append(receipt)
                    save(run / 'completed.json', receipts)
                    print('COMPLETE', alg, args.variant, j, result['success_count'], flush=True)
                except BaseException as exc:
                    status.update(status='failed', error=repr(exc), traceback=traceback.format_exc(),
                                  updated_utc=base.utc())
                    save(attempt / 'failure.json', status)
                    save(run / 'status.json', status)
                    raise
        save(run / 'result.json', dict(status='complete', windows=receipts, completed_utc=base.utc()))
        save(run / 'status.json', dict(status='complete', completed_windows=len(receipts), completed_utc=base.utc()))


if __name__ == '__main__':
    main()
