"""Run the frozen December 4 CPU/JPEG winner on all 100 development episodes.

Both algorithms run all five original measurement windows afresh. Completed
windows are immutable. A failed/incomplete attempt remains available for
diagnosis and a new invocation resumes from the first uncommitted window.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback
from types import SimpleNamespace

import run_navigation_w4a8_silu_combined_v2_20261204 as winner
from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a8_gm_selective_jpeg_next_20261204 import cache_audit
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop

old = winner.old
RUN = ROOT/'logs/navigation_w4a8_winner100_20261205'
PRIOR = ROOT/'logs/navigation_w4a8_next_20261204'
BASELINE = ROOT/'reports/navigation_w4a8_same100_20261201.json'
FULL = ROOT/'data/baseline/navigation_repair_20261112/original100.json'
ALGORITHMS = ('awq', 'gptq')


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def identity(manifest):
    return list(zip(map(str, manifest['episodes']), map(str, manifest['trajectory_ids']), strict=True))


def plan_experiment():
    full = read(FULL)
    roster = identity(full)
    baseline = read(BASELINE)
    assert len(roster) == len(set(roster)) == 100
    assert baseline['roster'] == list(map(str, full['episodes']))
    manifests = [ROOT/old.MANIFEST]
    manifests += [ROOT/f'data/baseline/navigation_quant_20261201/extension_chunk{i:02d}.json' for i in range(1, 5)]
    chunks = [old.navigation.verify_manifest(p) for p in manifests]
    combined = [pair for m in chunks for pair in identity(m)]
    assert len(combined) == 100 and set(combined) == set(roster)
    assert all(len(m['episodes']) == 20 for m in chunks)
    hashes = {}
    groups = {}
    for algorithm in ALGORITHMS:
        source = PRIOR/f'silu_cpu_jpeg4_{algorithm}_v1'
        file = source/'protocol.json'
        prior = read(file)
        (session,) = prior['sessions']
        (binding,) = prior['bindings']
        result_file = source/('00_'+session['label'])/'result.json'
        previous = read(result_file)
        assert previous['status'] == 'complete' and previous['paired_comparison']['paired_quality_gate_passed']
        assert session == previous['session'] and session['algorithm'] == algorithm
        assert previous['model_weights_sha256'] == binding['model_weights_sha256']
        assert session['service_entry'] == 'checks/serve_navigation_w4a8_silu_cpu_jpeg_20261204.py'
        assert session['selection_sha256'] == digest(ROOT/session['selection'])
        group = baseline['groups'][algorithm+'_candidate']
        assert group['case_count'] == 100 and group['model_weights_sha256'] == binding['model_weights_sha256']
        assert len(group['batches']) == len(chunks)
        for batch, manifest in zip(group['batches'], chunks):
            assert digest(ROOT/batch['source']) == batch['source_sha256']
            assert digest(ROOT/batch['manifest_source']) == batch['manifest_sha256']
            assert identity(read(ROOT/batch['manifest_source'])) == identity(manifest)
            before = batch['effective_engine'].copy()
            after = binding['effective_engine'].copy()
            assert Path(before.pop('custom_module_map')).name == 'navigation_w4a8_opt_module_map_20261130.py'
            assert Path(after.pop('custom_module_map')).name == 'navigation_w4a8_silu_fusion_module_map_20261204.py'
            assert before == after
        for name, expected in prior['source_sha256'].items():
            assert hashes.setdefault(name, expected) == expected
        groups[algorithm] = dict(session=session, fixed_evidence=binding,
            verified_winner_result=relative(result_file), verified_winner_result_sha256=digest(result_file),
            historical_protocol=relative(file), historical_protocol_sha256=digest(file),
            paired_baseline_sources=[b['source'] for b in group['batches']])
    for name, expected in hashes.items():
        assert digest(ROOT/name) == expected, 'Frozen source changed: '+name
    return dict(case_count=100, fresh_evaluations=200, groups=groups, frozen_sources=hashes,
        baseline_source=relative(BASELINE), baseline_sha256=digest(BASELINE),
        full_manifest=relative(FULL), full_manifest_sha256=digest(FULL),
        chunks=[dict(index=i, source=relative(p), sha256=digest(p), episode_ids=m['episodes'])
                for i,(p,m) in enumerate(zip(manifests, chunks),1)],
        cache_epoch='Reset before each original environment reset, including warmups; episode starts cold.',
        sampling='Same five 20-case windows as baseline; real navigation HTTP, natural EOS, whole-card 200ms.',
        independence='Established development cases, four pilot cases included and freshly rerun; no replay data.',
        acceptance='Completed evidence is committed regardless of navigation success or trajectory divergence.')


def snapshot(protocol):
    protocol_path = RUN/'protocol.json'
    if protocol_path.exists():
        assert read(protocol_path) == protocol, 'Frozen protocol differs from earlier invocation'
    else:
        save(protocol_path, protocol)
    for name, sha in protocol['frozen_sources'].items():
        destination = RUN/'source_snapshot'/name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, destination)
        assert digest(destination) == sha
    script = Path(__file__).resolve()
    path = RUN/'controller_revisions'/(digest(script)+'.py')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(script, path)


def scoped_save(path, value):
    if Path(path).name == 'case_manifest.json':
        value = dict(value, scope='New fixed-100 closed-loop navigation; December 4 winner, paired 20-case measurement window')
    if Path(path).name == 'result.json':
        value = dict(value, quality_scope='Fixed 100 development cases, one completed 20-case window')
    save(path, value)


class EvaluatorWatch:
    """Only time out an owned evaluator with no new console output for 20 minutes."""
    def __init__(self, child, console):
        self.child = child
        self.console = console
        self.timed_out = False

    def __getattr__(self, name):
        return getattr(self.child, name)

    def poll(self):
        code = self.child.poll()
        if code is None and not self.timed_out and time.time()-self.console.stat().st_mtime > 1200:
            self.timed_out = True
            raise TimeoutError('No owned evaluator console activity for 1200 seconds')
        return code


def popen(command, **kwargs):
    evaluator = 'checks/run_navigation_precision_diagnostic.py'
    if evaluator not in command:
        return subprocess.Popen(command, **kwargs)
    argv = list(command)
    argv[argv.index(evaluator)] = 'checks/run_navigation_vision_evaluator_20261204.py'
    directory = Path(argv[argv.index('--output')+1]).parent
    argv += ['--cache-service-dir', str(directory/'service')]
    child = subprocess.Popen(argv, **kwargs)
    save(directory/'evaluator_effective_command.json', dict(argv=argv, pid=child.pid,
        wrapper_only_change='Original evaluator with a cache epoch at every actual environment reset'))
    return EvaluatorWatch(child, directory/'navigation_console.log')


def audit_window(directory, result):
    # Receipts themselves remain on disk. Keep their actual source and SHA in
    # the index rather than duplicating every large per-forward kernel record.
    cache = cache_audit(directory, result)
    for entry in cache['formal_request_receipts']:
        del entry['receipt']
    fusion = winner.silu_audit(directory, result)
    for entry in fusion['requests']:
        del entry['receipt']
    result.update(cache_audit=cache, silu_audit=fusion,
        phases_with_logits=winner.phase_with_logits(directory/'service', 4, result['timing_end_exclusive']),
        quality_scope='Fixed 100 development cases; keep failures and paired trajectory differences',
        decode_install=read(directory/'service/w4a8_decode_install.json'),
        decode_repack=read(directory/'service/w4a8_decode_repack.json'))


def check_result(result, group, manifest):
    assert result['status'] == 'complete' and result['case_count'] == len(manifest['episodes'])
    assert result['session'] == group['session']
    assert result['model_weights_sha256'] == group['fixed_evidence']['model_weights_sha256']
    expected = dict(identity(manifest))
    actual = {str(e['episode_id']): str(e['trajectory_id']) for e in result['episodes']}
    assert actual == expected and len(result['episodes']) == len(expected)


def execute(protocol, args):
    old.subprocess = SimpleNamespace(Popen=popen, STDOUT=subprocess.STDOUT)
    old.save = scoped_save
    old.matched.checked_read = winner.decode_fixed.checked_read
    old.candidate_coverage = winner.decode_coverage
    signal.signal(signal.SIGTERM, stop)
    completed = []
    for chunk in protocol['chunks']:
        for ordinal, algorithm in enumerate(ALGORITHMS):
            group = protocol['groups'][algorithm]
            session = group['session']
            manifest_path = ROOT/chunk['source']
            assert digest(manifest_path) == chunk['sha256']
            manifest = old.navigation.verify_manifest(manifest_path)
            base = RUN/algorithm/f"chunk{chunk['index']:02d}"
            accepted = base/'accepted.json'
            if accepted.exists():
                pointer = read(accepted)
                path = ROOT/pointer['result_relative_to_root']
                assert path.resolve().is_relative_to(base.resolve()) and digest(path) == pointer['sha256']
                check_result(read(path), group, manifest)
                completed.append(pointer)
                continue
            for name, sha in protocol['frozen_sources'].items():
                assert digest(ROOT/name) == sha, 'Frozen source changed: '+name
            assert digest(ROOT/session['selection']) == session['selection_sha256']
            compute = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                              '--format=csv,noheader'], text=True).strip()
            if compute:
                raise RuntimeError('GPU compute already active: '+compute)
            if shutil.disk_usage(ROOT).free < 3*1024**3:
                raise OSError('Less than 3 GiB free at start of a new measurement window')
            base.mkdir(parents=True, exist_ok=True)
            number = max((int(p.name[7:]) for p in base.glob('attempt*') if p.name[7:].isdigit()), default=0)+1
            attempt = base/f'attempt{number:02d}'
            attempt.mkdir()
            current = dict(status='running', algorithm=algorithm, chunk=chunk['index'],
                           complete_windows=len(completed), current_attempt=relative(attempt),
                           updated_utc=old.utc(), pid=os.getpid())
            save(RUN/'status.json', current)
            print('START', algorithm, chunk['index'], relative(attempt), flush=True)
            try:
                options = SimpleNamespace(startup_timeout=args.startup_timeout,
                    base_port=args.base_port+(chunk['index']-1)*2+ordinal+(number-1)*16)
                assert 1024 <= options.base_port <= 65535
                result = old.run_session(attempt, 0, session, manifest, group['fixed_evidence'], options)
                check_result(result, group, manifest)
                directory = attempt/result['directory']
                audit_window(directory, result)
                path = directory/'result.json'
                result['paired_baseline_result'] = group['paired_baseline_sources'][chunk['index']-1]
                result['controller_sha256'] = digest(Path(__file__))
                save(path, result)
                pointer = dict(result_relative_to_root=relative(path), sha256=digest(path),
                               completed_utc=old.utc(), episode_ids=chunk['episode_ids'], algorithm=algorithm)
                save(accepted, pointer)
                completed.append(pointer)
                save(RUN/'completed.json', completed)
                print('COMPLETE', algorithm, chunk['index'], result['success_count'], flush=True)
            except BaseException as error:
                failure = dict(current, status='failed', error=repr(error), traceback=traceback.format_exc(),
                               updated_utc=old.utc())
                save(attempt/'failure.json', failure)
                save(RUN/'status.json', failure)
                raise
    save(RUN/'result.json', dict(status='complete', completed_utc=old.utc(), windows=completed))
    save(RUN/'status.json', dict(status='complete', completed_windows=len(completed), completed_cases=200,
                                updated_utc=old.utc()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-port', type=int, default=25940)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = plan_experiment()
    if not args.execute:
        print(json.dumps(dict(status='cpu_verified', cases=plan['case_count'], fresh_evaluations=200,
                              checkpoints=10, cuda_started=False)))
        return
    with ExitStack() as stack:
        for name in LOCKS:
            handle = stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        snapshot(plan)
        save(RUN/'ownership.json', dict(pid=os.getpid(), process_group=os.getpgrp(), locks=LOCKS,
                                       started_utc=old.utc(), controller_sha256=digest(Path(__file__))))
        execute(plan, args)


if __name__ == '__main__':
    main()
