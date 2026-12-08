"""New same-20 old/candidate W4A8 navigation validation; never edits history.

Requires matching four-cell fixed-input equivalence evidence before any GPU
work. Original natural-output policy/evaluator remain byte-identical. Only
main() without --check-only launches owned, serial model/evaluator processes.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import time
import traceback

import run_navigation_w4a8_opt_20261130 as matched
import run_navigation_latency_navigation_20261120 as navigation
from navigation_stage2_common import ROOT, read, digest
from run_navigation_repair_checked import audit_navigation, inspect_timing
from navigation_repair_output_gate import inspect_answer

fixed = matched.fixed
save, utc, project_path = matched.save, matched.utc, matched.project_path
MANIFEST = 'data/baseline/navigation_repair_20261112/subset20.json'
CELLS = {'0_18', '0_64', '1_18', '1_64'}


def fixed_evidence(paths, session):
    """Bind successful complete same-weight fixed outputs and exact source bytes."""
    matches = []
    for path in paths:
        run = project_path(path)
        protocol, result = read(run/'protocol.json'), read(run/'result.json')
        if (read(run/'status.json')['status'] != 'complete' or result['status'] != 'complete'
                or set(protocol['cells']) != CELLS or protocol['repeats'] < 10
                or protocol['warmups'] < 2 or protocol['common_engine'] != matched.ENGINE
                or protocol['http_mode'] != 'nonstream'):
            continue
        algorithm = session['algorithm']
        gates = [row for row in result['comparisons'] if row['algorithm'] == algorithm
                 and row['is_candidate_equivalence_gate']]
        if (len(gates) != 4 or {row['cell'] for row in gates} != CELLS
                or not all(row['exact_output_tokens_equal'] and
                           row['within_arm_repeated_outputs_identical'] for row in gates)):
            continue
        for tested in result['sessions']:
            if tested['session'] != session:
                continue
            assert all(tested['cells'][cell]['n'] >= 10 for cell in CELLS)
            for name, expected in tested['service_sources_sha256'].items():
                assert digest(ROOT/'checks'/name) == expected, 'Changed fixed runtime: '+name
            assert tested['model_weights_sha256'] == fixed.FROZEN[algorithm]
            assert tested['recipe']['weight_bits'] == 4 and tested['recipe']['activation_bits'] == 8
            if session['arm'] == 'candidate':
                assert tested['candidate_execution_audit']['passed']
                assert session['selection_sha256'] == digest(project_path(session['selection']))
            matches.append(dict(study=run.relative_to(ROOT).as_posix(),
                result_sha256=digest(run/'result.json'), protocol_sha256=digest(run/'protocol.json'),
                fixed_session=tested['directory'], fixed_session_result_sha256=digest(run/tested['directory']/'result.json'),
                model_weights_sha256=tested['model_weights_sha256'], requested_engine=tested['engine'],
                effective_engine=tested['effective_execution']['effective_engine_config'],
                source_sha256=tested['service_sources_sha256'],
                actual_input_tensors=result['actual_input_tensors'],
                fixed_candidate_output_equivalence='passed_same_algorithm_old_w4a8_four_cells'))
    assert matches, 'No complete matching 4-cell x10 old/candidate fixed evidence: '+session['label']
    return matches[-1]


def candidate_coverage(service, begin, end):
    rows = []
    for index in range(begin, end):
        path = service/f'w4a8_opt_execution_{index:03d}.json'
        receipt, timing = read(path), read(service/f'timing_{index:03d}.json')
        assert receipt['index'] == timing['index'] == index
        assert receipt['candidate_prefill_module_count'] == 144
        assert receipt['old_decode_capture_module_count'] == 144
        routes = receipt['python_projection_calls_by_route']
        assert routes.get('candidate_prefill') == 144 and not routes.get('old_prefill_fallback', 0)
        assert not receipt['unexpected_capture_calls'] and receipt['compile_cache_unchanged']
        assert receipt['prefill_rows'] == [timing['steps'][0]['rows']]
        rows.append(dict(index=index, prefill_rows=receipt['prefill_rows'],
                         candidate_projection_count=144, receipt_sha256=digest(path)))
    assert rows, 'No candidate navigation requests audited'
    return dict(passed=True, actual_requests=len(rows), all_candidate_prefill_projection_count=144,
                old_decode_graph_capture_projection_count=144, fallback_requests=0, requests=rows)


def phase_summary(service, begin, end):
    rows = []
    for index in range(begin, end):
        timing = read(service/f'timing_{index:03d}.json')
        prefill, decodes = timing['steps'][0], timing['steps'][1:]
        assert prefill['phase'] == 'prefill' and decodes
        assert all(step['phase'] == 'decode' and step['execution_mode'] == 'replay' for step in decodes)
        rows.append(dict(index=index, vision_ms=prefill['timers']['vision']['cuda_interval_ms'],
            model_prefill_ms=prefill['timers']['model']['cuda_interval_ms'],
            language_prefill_ms=prefill['timers']['language']['cuda_interval_ms'],
            decode_forwards=len(decodes),
            decode_total_ms=sum(step['timers']['model']['cuda_interval_ms'] for step in decodes)))
    return dict(requests=len(rows),
        **{name:dict(p50=statistics.median([row[name] for row in rows]),
                     p95=fixed.quantile([row[name] for row in rows], .95))
           for name in ('vision_ms', 'model_prefill_ms', 'language_prefill_ms')},
        actual_decode_forwards=sum(row['decode_forwards'] for row in rows),
        decode_ms_per_actual_forward=sum(row['decode_total_ms'] for row in rows)/
                                     sum(row['decode_forwards'] for row in rows),
        request_rows=rows)


def run_session(run, number, session, manifest, evidence, args):
    directory = run/f"{number:02d}_{session['label']}"
    service = directory/'service'
    service.mkdir(parents=True)
    save(service/'request_plan.json', [dict(phase='input_warmup', sample=i, tokens=0, repeat=0) for i in (0, 1)])
    env = {key:value for key,value in os.environ.items() if not key.startswith('PROJECT2_')}
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', LIBGL_ALWAYS_SOFTWARE='1')
    env['PATH'] = '/usr/lib/wsl/lib:'+env.get('PATH', '')
    env.pop('DISPLAY', None)
    env.pop('CUDA_VISIBLE_DEVICES', None)
    env.update(session['env'])
    port = args.base_port+number
    command = [fixed.PYTHON, '-B', '-u', str(project_path(session['service_entry'])),
        '--group', session['group'], '--run-dir', str(service), '--port', str(port)]+session['extra_args']
    save(directory/'fixed_evidence_binding.json', evidence)
    save(directory/'command.json', dict(argv=command, session=session))
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', port))
    child = evaluator = None
    try:
        with (directory/'service_console.log').open('x') as console:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=console,
                stderr=subprocess.STDOUT, start_new_session=True)
        save(directory/'ownership.json', dict(service_pid=child.pid, service_process_group=child.pid,
             controller_pid=os.getpid(), port=port, created_utc=utc()))
        deadline = time.monotonic()+args.startup_timeout
        while True:
            assert child.poll() is None, 'Service exited during startup'
            try:
                with fixed.OPENER.open(f'http://127.0.0.1:{port}/v1/models', timeout=3) as response:
                    assert json.load(response)['data'][0]['id'] == session['model_name']
                break
            except OSError:
                assert time.monotonic() < deadline, 'Service startup timeout'
                time.sleep(2)
        launch = matched.checked_read(service/'launch.json')
        assert launch['engine'] == evidence['requested_engine']
        assert launch['model_weights_sha256'] == evidence['model_weights_sha256']
        assert launch['sources_sha256'] == evidence['source_sha256']
        assert read(service/'effective_inprocess_engine.json')['effective_engine_config'] == evidence['effective_engine']
        native = read(service/'execution_audit.json')
        assert native['first_native_forward_verified'] and native['native_awq_receipt']['verified']
        assert native['native_awq_receipt']['module_count'] == 144
        assert native['native_awq_receipt']['loaded_quantized_tensor_count'] == 756
        assert read(service/'startup_graph_capture.json')['actual_capture_observed']
        payloads = {sample:json.loads(fixed.prepare_input(1., sample, 'navigation')[-1]) for sample in (0, 1)}
        smokes = []
        for sample in (0, 1):
            row = fixed.request(port, session['model_name'],
                dict(phase='input_warmup', sample=sample, tokens=0, repeat=0), payloads, 'nonstream', 0.)
            gate = inspect_answer(row['response'])
            save(directory/f'natural_output_gate_{sample}.json', gate)
            assert gate['passed'], 'Natural smoke failed'
            smokes.append(row)
            save(directory/'input_warmups.json', smokes)
        for length in (701, 2815):
            observed = read(service/f'input_{length}.json')
            assert {key:observed[key] for key in ('input_ids', 'pixel_values')} == evidence['actual_input_tensors'][str(length)]
        actual_manifest = dict(manifest, model=session['model_name'], dtype='W4A8',
            w4a8_optimization_session=session, scope='New same20 W4A8 execution comparison; not historical repair100')
        save(directory/'case_manifest.json', actual_manifest)
        folder = directory/'navigation'
        evaluator_command = ['bash', 'scripts/run_habitat_task_python.sh', '-u',
            'checks/run_navigation_precision_diagnostic.py', '--policy', 'memory',
            '--manifest', str(directory/'case_manifest.json'), '--output', str(folder),
            '--endpoint', f'http://127.0.0.1:{port}/v1']
        with (directory/'navigation_console.log').open('x') as console:
            evaluator = subprocess.Popen(evaluator_command, cwd=ROOT, env=env, stdout=console,
                stderr=subprocess.STDOUT, start_new_session=True)
        save(directory/'evaluator_ownership.json', dict(pid=evaluator.pid, process_group=evaluator.pid,
             argv=evaluator_command, created_utc=utc()))
        while evaluator.poll() is None:
            assert child.poll() is None, 'Service exited during navigation'
            time.sleep(3)
        assert evaluator.returncode == 0, 'Evaluator failed; partial evidence retained'
        tail = fixed.request(port, session['model_name'],
            dict(phase='flush', sample=0, tokens=0, repeat=0), payloads, 'nonstream', 0.)
        save(directory/'tail_request.json', tail)
        result = audit_navigation(folder, service, first_index=2)
        for index, row in enumerate(smokes):
            inspect_timing(service, index, row['usage'])
        # Two shape smokes and two evaluator warmups precede actual navigation.
        phases = phase_summary(service, 4, result['timing_end_exclusive'])
        assert phases['requests'] == result['actual_model_calls']
        assert phases['language_prefill_ms']['p50'] == result['stage_summary']['prefill_language_p50_ms']
        assert phases['actual_decode_forwards'] == result['stage_summary']['actual_decode_forwards']
        result.update(session=session, directory=directory.relative_to(run).as_posix(),
            fixed_evidence_binding=evidence, engine=launch['engine'], recipe=launch['recipe'],
            model_weights_sha256=launch['model_weights_sha256'], source_sha256=launch['sources_sha256'],
            phase_summary=phases, trajectory_evidence=navigation.trajectory_evidence(folder, manifest['episodes']),
            timing_navigation_first_actual_request=4, passed_stability=result['error_count'] == 0 and not result['warmup_errors'],
            gpu_samples_sha256=digest(folder/'gpu_samples.csv'), memory_sampling_target_ms=200,
            memory_scope='Whole-card peak during original evaluator lifetime, including its two warmups and environment setup; excludes service startup, shape smokes and final flush.',
            quality_scope='Same frozen20, descriptive paired validation; no claim of same100 quality equivalence.',
            phase_scope='CUDA event intervals per actual navigation request; model prefill contains vision/language and is not their sum. Decode divides by actual graph forwards, not emitted tokens.')
        if session['arm'] == 'candidate':
            result['candidate_execution_audit'] = candidate_coverage(service, 4, result['timing_end_exclusive'])
            result['candidate_install_sha256'] = digest(service/'w4a8_opt_install.json')
        save(directory/'result.json', result)
        return result
    finally:
        fixed.stop_owned(evaluator)
        fixed.stop_owned(child)
        save(directory/'cleanup.json', dict(completed_utc=utc(), service_pid=child.pid if child else None,
             evaluator_pid=evaluator.pid if evaluator else None))


def compare(results):
    rows = []
    for candidate in results:
        if candidate['session']['arm'] != 'candidate':
            continue
        references = [row for row in results if row['session']['arm'] == 'old_w4a8' and
                      row['session']['algorithm'] == candidate['session']['algorithm']]
        for reference in references:
            assert reference['model_weights_sha256'] == candidate['model_weights_sha256']
            trajectory = navigation.compare_trajectories(reference['trajectory_evidence'], candidate['trajectory_evidence'])
            assert trajectory['all_initial_inputs_equal'], 'Cross-arm initial navigation inputs differ'
            rows.append(dict(algorithm=candidate['session']['algorithm'], reference='old_w4a8', arm='candidate',
                trajectory_comparison=trajectory, sr_delta=candidate['sr']-reference['sr'],
                spl_delta=candidate['spl']-reference['spl'],
                http_p50_ratio=candidate['request_median_s']/reference['request_median_s'],
                http_p95_ratio=candidate['request_p95_s']/reference['request_p95_s'],
                sampled_whole_card_peak_ratio=candidate['sampled_whole_card_peak_mib']/reference['sampled_whole_card_peak_mib'],
                comparison_scope='Same20 roster and same checkpoint. If trajectories differ, request inputs/counts also may differ; aggregate HTTP ratios are not matched fixed-input speedups.',
                exact_trajectory_equality_required=False))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--groups', nargs='+', choices=('awq', 'gptq'), default=['awq'])
    parser.add_argument('--arms', nargs='+', choices=('old_w4a8', 'candidate'), default=['old_w4a8', 'candidate'])
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--selection-awq', type=Path)
    parser.add_argument('--selection-gptq', type=Path)
    parser.add_argument('--service-entry', default=matched.SERVICE)
    parser.add_argument('--fixed-study', nargs='+', type=Path, default=[])
    parser.add_argument('--base-port', type=int, default=24940)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    assert len(set(args.groups)) == len(args.groups) and len(set(args.arms)) == len(args.arms)
    manifest = navigation.verify_manifest(project_path(MANIFEST))
    assert len(manifest['episodes']) == 20
    sessions = matched.sessions_for(args)
    assert 1024 <= args.base_port < 65536-len(sessions)
    for session in sessions:
        if session['arm'] == 'candidate':
            selection = read(project_path(session['selection']))
            assert selection['dispatch_policy'] == 'representative_17_701_2815', 'Navigation requires prewarmed representative dispatch'
            shapes = {(int(row['m']), int(row['k']), int(row['n'])) for row in selection['shapes']}
            projections = {(k,n) for m,k,n in shapes}
            assert len(projections) == 4 and all((m,k,n) in shapes for m in (17,701,2815) for k,n in projections)
    evidence = [fixed_evidence(args.fixed_study, session) for session in sessions] if args.fixed_study else []
    if args.check_only:
        print(json.dumps(dict(status='cpu_configuration_checked', case_count=20, sessions=sessions,
            fixed_evidence_bound=len(evidence), engine=matched.ENGINE, gpu_started=False), ensure_ascii=False, indent=2))
        return
    assert args.output is not None and len(evidence) == len(sessions), 'Fresh output and matching fixed evidence required'
    run = project_path(args.output)
    assert run.is_relative_to(ROOT/'logs/navigation_w4a8_opt_20261130') and not run.exists()
    import fcntl
    locks, completed = [], []
    try:
        for name in ('tmp/navigation_repair_gpu.lock', 'logs/navigation_latency_study_20261120.lock'):
            handle = (ROOT/name).open('a+')
            locks.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compute = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
            '--format=csv,noheader'], text=True).strip()
        assert not compute, 'GPU compute already active: '+compute
        run.mkdir(parents=True)
        sources = {project_path(__file__), Path(matched.__file__), Path(navigation.__file__), Path(fixed.__file__)}
        sources.update(ROOT/'checks'/name for item in evidence for name in item['source_sha256'])
        sources.update(project_path(name) for name in ('checks/run_navigation_repair_checked.py',
            'checks/run_navigation_precision_diagnostic.py', 'checks/simplevln_policy.py',
            'checks/simplevln_env.py', 'checks/navigation_precision_quality.py',
            'checks/run_closed_loop_baseline.py', 'scripts/run_habitat_task_python.sh',
            'tmp/habitat_setup/navigation_source_review/eval/vln/eval.py'))
        hashes = {}
        for source in sorted(sources):
            relative = source.relative_to(ROOT)
            target = run/'source_snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[relative.as_posix()] = digest(target)
        save(run/'protocol.json', dict(created_utc=utc(), sessions=sessions, case_count=20,
            manifest_path=MANIFEST, manifest_sha256=digest(project_path(MANIFEST)), source_sha256=hashes,
            engine=matched.ENGINE, fixed_study_bindings=evidence, memory_sampling_target_ms=200,
            navigation='Original policy memory; temperature0.3/top_p0.95/max512/seed7/400steps; natural EOS; no forced output tokens or added navigation idle.',
            timing='Exclude two explicit shape smokes, two evaluator warmups and final natural flush.',
            scope='New same20 old/candidate W4A8 cohort; never merged into historical100.'))
        save(run/'original_manifest.json', manifest)
        for number, session in enumerate(sessions):
            save(run/'status.json', dict(status='running', current_session=session['label'], completed=len(completed)))
            result = run_session(run, number, session, manifest, evidence[number], args)
            completed.append(result)
            save(run/'completed.json', completed)
            for source, expected in hashes.items():
                assert digest(ROOT/source) == expected, 'Source changed during cohort: '+source
        comparisons = compare(completed)
        save(run/'result.json', dict(status='complete', completed_utc=utc(), sessions=completed,
             comparisons=comparisons, quality_equivalence_claim=False,
             all_sessions_stable=all(row['passed_stability'] for row in completed)))
        save(run/'status.json', dict(status='complete', completed=len(completed)))
        print(json.dumps(dict(status='complete', output=str(run), sessions=len(completed), cases_per_session=20)))
    except BaseException as error:
        if run.exists():
            save(run/'failure.json', dict(error=repr(error), traceback=traceback.format_exc(), created_utc=utc()))
            save(run/'status.json', dict(status='failed', completed=len(completed)))
        raise
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    main()
