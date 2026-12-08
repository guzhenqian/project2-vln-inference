"""New matched W4A8 study; archived controllers and runtimes remain unchanged.

Only main() without --check-only starts owned, serial GPU services. Reuses the
archived fixed-input request/phase reader. All arms use in-process interval=2.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import threading
import types

import run_navigation_latency_study_20261120 as fixed

ROOT = Path(__file__).resolve().parents[1]
RAW_READ = fixed.read
RAW_THREADING = fixed.threading
SERVICE = 'checks/serve_navigation_w4a8_opt_20261130.py'
ARMS = ('w4a16', 'old_w4a8', 'candidate')
COMMON_ENV = {'PROJECT2_LATENCY_EXECUTOR': 'uni',
              'PROJECT2_LATENCY_PREFILL_INTERVAL': '2',
              'PROJECT2_LATENCY_INPROCESS': '1'}
ENGINE = dict(dtype='float16', tp=1, dp=1, session_len=4096,
              max_batch_size=1, max_prefill_token_num=3072,
              num_gpu_blocks=64, block_size=64, prefill_interval=2,
              eager_mode=False, enable_prefix_caching=False,
              enable_microbatch=False, quant_policy=0,
              distributed_executor_backend='uni')


def utc():
    return datetime.now(timezone.utc).isoformat()


def project_path(value):
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    assert path.is_relative_to(ROOT) and path.name.lower() != 'server.md', path
    return path


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def checked_read(path):
    """Fail before measured requests if requested/effective execution differs."""
    value = RAW_READ(path)
    path = Path(path)
    if path.name == 'launch.json':
        for key, expected in ENGINE.items():
            assert value['engine'][key] == expected, (path, key, value['engine'].get(key), expected)
        assert value['recipe']['weight_bits'] == 4
        assert value['recipe']['activation_bits'] == (16 if value['group'].endswith('w4a16') else 8)
        actual = RAW_READ(path.with_name('effective_inprocess_engine.json'))
        assert actual['native_engine_observed']
        assert actual['executor_class'].endswith('UniExecutor')
        effective = actual['effective_engine_config']
        for key, expected in ENGINE.items():
            assert effective[key] == expected, ('effective', key, effective.get(key), expected)
        assert effective['enable_mp_engine'] is False
        if value.get('arm') == 'candidate':
            assert actual['model_class'].endswith('W4A8OptimizedPrefillModel')
            installed = RAW_READ(path.with_name('w4a8_opt_install.json'))
            assert installed['actual_projection_count'] == 144
            assert installed['checkpoint_sha256'] == value['model_weights_sha256']
            assert installed['selection_sha256'] == value['selection_sha256']
            assert installed['kernel_sha256'] == fixed.digest(ROOT/'checks/navigation_w4a8_opt_kernels_20261130.py')
            assert installed['weight_requantization'] is False
    return value


class SamplingEvent(threading.Event):
    """The reused sampler calls wait(1); this study uses a 200 ms target."""
    def wait(self, timeout=None):
        return super().wait(0.2 if timeout == 1 else timeout)


def sessions_for(args):
    sessions = []
    service = project_path(args.service_entry)
    assert service.is_file(), service
    for algorithm in args.groups:
        for arm in args.arms:
            group = algorithm + ('_w4a16' if arm == 'w4a16' else '_w4a8')
            session = dict(group=group, algorithm=algorithm, arm=arm,
                           label=algorithm + '_' + arm, service_entry=service.relative_to(ROOT).as_posix(),
                           model_name='navigation-repair-' + group, env=dict(COMMON_ENV),
                           extra_args=['--algorithm', algorithm, '--arm', arm])
            if arm == 'candidate':
                selected = getattr(args, 'selection_' + algorithm) or args.selection
                assert selected is not None, 'Candidate requires --selection or --selection-' + algorithm
                selected = project_path(selected)
                assert selected.is_file(), selected
                session['extra_args'] += ['--selection', str(selected)]
                session['selection'] = selected.relative_to(ROOT).as_posix()
                session['selection_sha256'] = fixed.digest(selected)
            if arm == 'w4a16':
                table = project_path('logs/navigation_repair_20261112/initial_sequence_v1/w4_screens/'
                                     + group + '/service/repair_execution_audit.json')
                assert table.is_file(), table
                session['frozen_table'] = table.relative_to(ROOT).as_posix()
            sessions.append(session)
    return sessions


def augment_session(result, directory):
    launch = RAW_READ(directory / 'service/launch.json')
    samples = RAW_READ(directory / 'gpu_samples.json')
    memory = [float(row['value'].split(',')[0].strip()) for row in samples if 'value' in row]
    assert memory, 'No valid whole-card memory samples'
    result.update(model_weights_sha256=launch['model_weights_sha256'],
                  model_config_sha256=launch['model_config_sha256'],
                  recipe=launch['recipe'], engine=launch['engine'],
                  effective_execution=RAW_READ(directory / 'service/effective_inprocess_engine.json'),
                  sampled_whole_card_peak_mib=max(memory),
                  memory_scope='Whole-card session peak, sampling target 200ms plus telemetry call time; includes warmups and tail, excludes service startup before readiness.',
                  telemetry_errors=[row for row in samples if 'error' in row],
                  service_sources_sha256=launch['sources_sha256'])
    result['source_files_sha256'] = {name: fixed.digest(directory / name) for name in
        ('requests.json', 'gpu_samples.json', 'service/launch.json',
         'service/request_plan.json', 'service/execution_audit.json',
         'service/startup_graph_capture.json', 'service/effective_inprocess_engine.json')}
    if result['session']['arm'] == 'candidate':
        receipts = {}
        for measurement in result['measurements']:
            name = f"service/w4a8_opt_execution_{measurement['index']:03d}.json"
            receipt = RAW_READ(directory/name)
            assert receipt['index'] == measurement['index']
            assert receipt['candidate_prefill_module_count'] == 144
            assert receipt['old_decode_capture_module_count'] == 144
            assert receipt['python_projection_calls_by_route'].get('candidate_prefill') == 144
            assert not receipt['python_projection_calls_by_route'].get('old_prefill_fallback', 0)
            assert not receipt['unexpected_capture_calls'] and receipt['compile_cache_unchanged']
            receipts[name] = fixed.digest(directory/name)
        result['candidate_execution_audit'] = dict(passed=True, measured_requests=len(receipts),
                                                  receipt_sha256=receipts)
        result['source_files_sha256']['service/w4a8_opt_install.json'] = fixed.digest(directory/'service/w4a8_opt_install.json')
    return result


def compare(results):
    lookup = {(r['session']['algorithm'], r['session']['arm']): r for r in results}
    comparisons = []
    for (algorithm, arm), candidate in lookup.items():
        for reference_arm in ('w4a16', 'old_w4a8'):
            if arm == reference_arm or (algorithm, reference_arm) not in lookup:
                continue
            reference = lookup[algorithm, reference_arm]
            for cell, values in candidate['cells'].items():
                baseline = reference['cells'][cell]
                assert values['semantic_payload_sha256'] == baseline['semantic_payload_sha256']
                exact = values['output_tokens_sha256'] == baseline['output_tokens_sha256']
                stable = values['output_sequences_identical'] and baseline['output_sequences_identical']
                metrics = {}
                for metric in ('prefill_vision_ms', 'prefill_language_ms', 'prefill_model_ms',
                               'decode_model_ms_per_actual_forward', 'http_total_s'):
                    metrics[metric] = {stat: values['metrics'][metric][stat] / baseline['metrics'][metric][stat]
                                       for stat in ('p50', 'p95')}
                comparisons.append(dict(algorithm=algorithm, arm=arm, reference_arm=reference_arm,
                                        cell=cell, ratios=metrics, exact_output_tokens_equal=exact,
                                        within_arm_repeated_outputs_identical=stable,
                                        is_candidate_equivalence_gate=arm == 'candidate' and reference_arm == 'old_w4a8',
                                        memory_peak_ratio=candidate['sampled_whole_card_peak_mib'] /
                                                          reference['sampled_whole_card_peak_mib']))
    return comparisons


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument('--output', type=Path)
    value.add_argument('--groups', nargs='+', choices=('awq', 'gptq'), default=['awq', 'gptq'])
    value.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    value.add_argument('--selection', type=Path)
    value.add_argument('--selection-awq', type=Path)
    value.add_argument('--selection-gptq', type=Path)
    value.add_argument('--service-entry', default=SERVICE)
    value.add_argument('--cells', nargs='+', default=['0_18', '0_64', '1_18', '1_64'])
    value.add_argument('--warmups', type=int, default=2)
    value.add_argument('--repeats', type=int, default=10)
    value.add_argument('--base-port', type=int, default=24910)
    value.add_argument('--idle-seconds', type=float, default=1.0)
    value.add_argument('--startup-timeout', type=int, default=1200)
    value.add_argument('--check-only', action='store_true')
    return value


def main():
    args = parser().parse_args()
    assert len(set(args.groups)) == len(args.groups) and len(set(args.arms)) == len(args.arms)
    assert args.warmups >= 1 and args.repeats >= 1 and args.idle_seconds >= 0
    assert 1024 <= args.base_port < 65000
    args.http_mode = 'nonstream'
    cells = fixed.parse_cells(args.cells)
    sessions = sessions_for(args)
    assert args.base_port + len(sessions) < 65536
    plan = fixed.build_plan(cells, args.warmups, args.repeats)
    if args.check_only:
        print(json.dumps(dict(status='cpu_plan_validated', sessions=sessions,
                              common_engine=ENGINE, http_mode=args.http_mode,
                              measured_requests_per_arm=len(cells)*args.repeats,
                              total_requests_per_arm=len(plan), gpu_started=False), ensure_ascii=False, indent=2))
        return
    assert args.output is not None, '--output is required for execution'
    run = project_path(args.output)
    assert run.is_relative_to(ROOT / 'logs/navigation_w4a8_opt_20261130') and not run.exists()
    import fcntl
    locks = []
    try:
        for name in ('tmp/navigation_repair_gpu.lock', 'logs/navigation_latency_study_20261120.lock'):
            handle = (ROOT / name).open('a+')
            locks.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compute = fixed.subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                    '--format=csv,noheader'], text=True).strip()
        assert not compute, 'GPU compute already active: ' + compute
        run.mkdir(parents=True)
        snapshot = run / 'source_snapshot'
        snapshot.mkdir()
        paths = {Path(__file__).resolve(), Path(fixed.__file__).resolve(), project_path(args.service_entry)}
        paths.update((ROOT/'checks').glob('*w4a8*20261130*.py'))
        paths.update(ROOT/'checks'/name for name in (
            'navigation_precision_repair_kernels.py', 'navigation_precision_repair_runtime.py',
            'navigation_repair_runtime.py', 'navigation_w4a16_fix_runtime.py',
            'navigation_w4a16_repair_kernels.py', 'navigation_w4a16_candidate_kernels.py',
            'navigation_stage2_common.py', 'check_navigation_awq_dart_request.py',
            'navigation_repair_output_gate.py', 'navigation_latency_inprocess_20261120.py'))
        sources = {}
        for path in sorted(paths):
            target = snapshot / path.name
            shutil.copyfile(path, target)
            sources[path.relative_to(ROOT).as_posix()] = fixed.digest(target)
        payloads, inputs, weights = {}, {}, {}
        for sample in (0, 1):
            source, settings, images, hashes, encoded = fixed.prepare_input(1., sample, 'navigation')
            payloads[sample] = json.loads(encoded)
            inputs[sample] = dict(id=source['id'], image_paths=images, image_sha256=hashes,
                                  payload_sha256=hashlib.sha256(encoded).hexdigest())
        for algorithm in args.groups:
            weights[algorithm] = fixed.digest(ROOT/fixed.GROUPS[algorithm]['model']/'model.safetensors')
            assert weights[algorithm] == fixed.FROZEN[algorithm]
        protocol = dict(created_utc=utc(), sessions=sessions, inputs=inputs, weight_sha256=weights,
                        sources_sha256=sources, common_engine=ENGINE, cells=args.cells,
                        warmups=args.warmups, repeats=args.repeats, http_mode='nonstream',
                        idle_seconds_outside_timer=args.idle_seconds, memory_sampling_target_ms=200,
                        sample_scope='Fixed inputs only; no navigation quality inference.',
                        timing_scope='Prefill includes native full vision/language. CUDA event intervals may include dispatch gaps. Decode divides by actual forwards including tail work. Warmups and final flush excluded.',
                        comparison_scope='Same algorithm/checkpoint; W4A16 is a precision reference. Only candidate versus old W4A8 tests execution equivalence.')
        save(run/'protocol.json', protocol)
        fixed.read = checked_read
        fixed.threading = types.SimpleNamespace(Thread=threading.Thread, Event=SamplingEvent)
        completed, tensors = [], {}
        for number, session in enumerate(sessions):
            save(run/'status.json', dict(status='running', session=session['label'], completed=len(completed)))
            result = fixed.run_session(run, number, session, args, payloads, cells, tensors)
            directory = run/result['directory']
            result = augment_session(result, directory)
            save(directory/'result.json', result)
            completed.append(result)
            save(run/'completed.json', completed)
            for source, expected in sources.items():
                assert fixed.digest(ROOT/source) == expected, 'Source changed during study: ' + source
        comparisons = compare(completed)
        gates = [row for row in comparisons if row['is_candidate_equivalence_gate']]
        passed = all(row['exact_output_tokens_equal'] and row['within_arm_repeated_outputs_identical'] for row in gates)
        verdict = ('passed' if passed else 'failed') if gates else 'not_checked_missing_comparator'
        result = dict(status='complete' if passed else 'output_equivalence_failed',
                      created_utc=utc(), sessions=completed, comparisons=comparisons,
                      candidate_output_equivalence_gate=verdict, actual_input_tensors=tensors,
                      protocol_sha256=fixed.digest(run/'protocol.json'),
                      limitations=['Fixed inputs are not navigation quality equivalence.',
                                   'Source kernel numerical/packing/PTX gates are separate prerequisites.',
                                   'Session memory peak is not fixed-cell memory or model allocator memory.',
                                   'Do not combine these interval2 inprocess timings with historical interval16 results.'])
        save(run/'comparisons.json', comparisons)
        save(run/'result.json', result)
        save(run/'status.json', dict(status=result['status'], completed=len(completed), output_gate=verdict))
        print(json.dumps(dict(output=str(run), status=result['status'], output_gate=verdict)))
        if not passed:
            raise RuntimeError('Candidate fixed-output equality failed; retained evidence requires review before navigation')
    except BaseException as error:
        if args.output is not None and project_path(args.output).exists():
            save(project_path(args.output)/'failure.json', dict(error=repr(error), created_utc=utc()))
        raise
    finally:
        fixed.read = RAW_READ
        fixed.threading = RAW_THREADING
        for handle in reversed(locks):
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    main()
