"""One additional pure SiLU/A8 arm over the frozen twelve-case real histories.

The completed baseline/winner replay supplies both references. This script never
starts either reference again. Default preflight is CPU-only; absent prerequisite
runs are reported as pending and are a hard error for --execute.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback

from navigation_stage2_common import ROOT, read, digest
import run_navigation_latency_study_20261120 as fixed
from run_w4a8_decode_same100_20261204 import (
    save, utc, stop, project, fixed_binding, audit_launch, augment_rows, LOCKS)
from run_w4a8_gm_cache_replay_20261204 import declared_sources
from run_w4a8_next_holdout_replay_20261204 import BASE, PURE, bundle_binding
from audit_w4a8_next_fusion_replay_20261204 import audit_fusion_launch, verify_fusion_requests
from navigation_w4a8_silu_evidence_20261204 import (
    micro_binding, fixed_binding as silu_fixed_binding, audit_numeric)

SERVICE = 'serve_navigation_w4a8_silu_fusion_20261204.py'
CLIENT = 'replay_w4a8_next_holdout_20261204.py'
MODE = 'groupmajor_dp4a_bn16'
PHASES = ('vision_ms', 'language_prefill_with_logits_ms',
          'model_prefill_with_logits_ms', 'decode_with_logits_total_ms')
MEMORY_WINDOW = ('200ms target whole-card sampling over formal replay client lifetime; '
                 'excludes startup, two shape smokes and final flush')


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def equivalent_engine(left, right):
    for key in ('engine', 'effective_engine_config'):
        a, b = (s['engine'] if key == 'engine' else s['effective_execution'][key]
                for s in (left, right))
        assert {k: v for k, v in a.items() if k != 'custom_module_map'} == {
            k: v for k, v in b.items() if k != 'custom_module_map'}
    assert {k: v for k, v in left['recipe'].items() if k != 'prefill_activation'} == {
        k: v for k, v in right['recipe'].items() if k != 'prefill_activation'}
    assert left['model_weights_sha256'] == right['model_weights_sha256']


def latency(rows):
    values = [r['http_s'] for r in rows]
    assert values and all(math.isfinite(v) and v > 0 for v in values)
    return dict(http_p50_s=statistics.median(values),
                http_p95_s=fixed.quantile(values, .95), http_mean_s=statistics.fmean(values))


def pairwise(left, right):
    a, b = left['request_rows'], right['request_rows']
    assert len(a) == len(b) > 0
    assert [(r['episode_id'], r['trajectory_id'], r['step'], r['input_sha256']) for r in a] == [
        (r['episode_id'], r['trajectory_id'], r['step'], r['input_sha256']) for r in b]
    pairs = []
    flags = ('output_utf8_bytes_equal', 'output_token_ids_equal', 'usage_equal',
             'finish_reason_equal', 'actual_decode_forwards_equal')
    for x, y in zip(a, b):
        pairs.append(dict(episode_id=x['episode_id'], trajectory_id=x['trajectory_id'], step=x['step'],
            input_sha256=x['input_sha256'], output_utf8_bytes_equal=x['output'].encode('utf-8') == y['output'].encode('utf-8'),
            output_token_ids_equal=x['output_token_ids'] == y['output_token_ids'], usage_equal=x['usage'] == y['usage'],
            finish_reason_equal=x['finish_reason'] == y['finish_reason'],
            actual_decode_forwards_equal=x['actual_decode_forwards'] == y['actual_decode_forwards'],
            left_http_s=x['http_s'], right_http_s=y['http_s'], saved_http_s=x['http_s'] - y['http_s'],
            reduction_percent=100 * (1 - y['http_s'] / x['http_s'])))
    per_case = []
    for eid in dict.fromkeys(r['episode_id'] for r in pairs):
        selected = [r for r in pairs if r['episode_id'] == eid]
        av = statistics.fmean(r['left_http_s'] for r in selected)
        bv = statistics.fmean(r['right_http_s'] for r in selected)
        per_case.append(dict(episode_id=eid, requests=len(selected), left_mean_s=av,
                             right_mean_s=bv, saved_mean_s=av-bv, reduction_percent=100*(1-bv/av)))
    ls, rs = latency(a), latency(b)
    return dict(inputs_bytewise_identical=True, actual_token_ids_observed=True,
        output_equivalence_passed=all(all(r[k] for k in flags) for r in pairs), requests=len(pairs),
        pairs=pairs, per_case=per_case, left=ls, right=rs,
        p50_reduction_percent=100*(1-rs['http_p50_s']/ls['http_p50_s']),
        p95_reduction_percent=100*(1-rs['http_p95_s']/ls['http_p95_s']),
        mean_reduction_percent=100*(1-rs['http_mean_s']/ls['http_mean_s']),
        mean_paired_saved_s=statistics.fmean(r['saved_http_s'] for r in pairs),
        case_equal_weight_mean_saved_s=statistics.fmean(r['saved_mean_s'] for r in per_case))


def referenced_receipts(value, evidence):
    """Validate saved cache/numeric evidence hashes, never checkpoint-sized files."""
    if isinstance(value, dict):
        if isinstance(value.get('source'), str) and isinstance(value.get('sha256'), str):
            path = project(value['source'])
            assert path.is_relative_to(ROOT/'logs') and path.suffix in ('.json', '.jsonl')
            assert digest(path) == value['sha256']
            evidence[value['source']] = value['sha256']
        for nested in value.values():
            referenced_receipts(nested, evidence)
    elif isinstance(value, list):
        for nested in value:
            referenced_receipts(nested, evidence)


def completed_reference(run, algorithm, manifest, bundle_evidence, gm_binding):
    assert run.is_relative_to(BASE)
    result, protocol = read(run/'result.json'), read(run/'protocol.json')
    assert result['status'] == 'complete' and result['algorithm'] == algorithm
    assert result['comparison']['output_equivalence_passed']
    assert protocol['algorithm'] == algorithm and protocol['bundle_binding'] == bundle_evidence
    assert protocol['fixed_binding'] == gm_binding
    assert protocol['timing_start'] == 2 and protocol['timing_end_exclusive'] == 2+len(manifest['entries'])
    assert protocol['generation'] == dict(temperature=.3, top_p=.95, max_tokens=512, seed=7,
                                           natural_eos=True, return_token_ids=True)
    evidence = {str((run/n).relative_to(ROOT)): digest(run/n) for n in ('result.json', 'protocol.json')}
    for name, sha in protocol['source_sha256'].items():
        assert digest(run/'source_snapshot'/name) == sha
    # The exact same client and its wire-format helpers must be used on all arms.
    for name in (CLIENT, 'replay_w4a8_decode_same100_20261204.py', 'replay_w4a8_same_payload_20261204.py'):
        assert protocol['source_sha256'][name] == digest(ROOT/'checks'/name)
    sessions = {s['arm']: s for s in result['sessions']}
    assert set(sessions) == {'baseline', 'candidate'}
    for arm, s in sessions.items():
        directory = project(s['source_directory'])
        assert directory.parent == run and read(directory/'result.json') == s
        service = directory/'service'
        assert all(protocol['source_sha256'].get(name) == sha for name, sha in s['service_sources_sha256'].items())
        assert s['status'] == 'complete' and s['requests'] == len(manifest['entries'])
        assert s['timing_start'] == 2 and s['timing_end_exclusive'] == 2+s['requests']
        assert s['memory_window'] == MEMORY_WINDOW
        raw = records(directory/'replay/requests.jsonl')
        client_result = read(directory/'replay/result.json')
        assert client_result == dict(requests=len(raw), cases=manifest['episodes'],
                                      status='complete', token_observation='message.gen_tokens')
        assert len(raw) == len(s['request_rows']) == len(manifest['entries'])
        for r, augmented, entry in zip(raw, s['request_rows'], manifest['entries']):
            assert (r['episode_id'], r['trajectory_id'], r['step']) == (
                entry['episode_id'], entry.get('trajectory_id'), entry['step'])
            assert all(augmented[k] == v for k, v in r.items())
            tokens = r['response']['choices'][0]['message']['gen_tokens']
            assert r['output_token_ids'] == tokens and len(tokens) == r['usage']['completion_tokens'] > 0
            assert r['output'] == r['response']['choices'][0]['message']['content']
            assert r['usage'] == r['response']['usage']
            assert r['finish_reason'] == r['response']['choices'][0]['finish_reason']
            assert r['output_token_ids_sha256'] == hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()
            assert r['finish_reason'] == 'stop'
        verified = copy.deepcopy(raw)
        augment_rows(service, verified, 2, MODE)
        assert verified == s['request_rows']
        for k, v in latency(raw).items():
            assert s[k] == v
        memory = [float(line.split(',')[1]) for line in (directory/'gpu_samples.csv').read_text().splitlines() if len(line.split(',')) >= 3]
        assert memory and s['sampled_whole_card_peak_mib'] == max(memory)
        binding = dict(gm_binding, service_source_sha256=s['service_sources_sha256'])
        if 'navigation_w4a8_silu_fusion_runtime_20261204.py' in s['service_sources_sha256']:
            launch, effective = audit_fusion_launch(service, binding)
            assert verify_fusion_requests(service, verified) == s['fusion_receipts']
        else:
            launch, effective = audit_launch(service, MODE, binding)
        assert launch['engine'] == s['engine'] and launch['recipe'] == s['recipe'] and effective == s['effective_execution']
        referenced_receipts(s.get('cache_audit'), evidence)
        for name in ('result.json', 'replay/requests.jsonl', 'replay/result.json', 'gpu_samples.csv',
                     'service/launch.json', 'service/effective_inprocess_engine.json'):
            evidence[str((directory/name).relative_to(ROOT))] = digest(directory/name)
        for row in verified:
            evidence[row['timing_source']] = row['timing_sha256']
            evidence[row['decode_receipt_source']] = row['decode_receipt_sha256']
    equivalent_engine(sessions['baseline'], sessions['candidate'])
    assert pairwise(sessions['baseline'], sessions['candidate'])['output_equivalence_passed']
    return sessions, dict(source=run.relative_to(ROOT).as_posix(), files_sha256=evidence,
                          order=protocol['order'], completed_utc=result['completed_utc'])


def assert_sources(sources):
    for name, expected in sources.items():
        assert digest(ROOT/'checks'/name) == expected, 'Source changed: '+name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=('awq', 'gptq'), required=True)
    for name in ('bundle', 'fixed-evidence', 'micro-evidence', 'silu-fixed-evidence', 'comparison-run', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--port', type=int, default=25780)
    parser.add_argument('--startup-timeout', type=int, default=1200)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    assert not (args.execute and args.check_only) and 1024 <= args.port < 65535
    run, bundle, study, micro, silu_study, reference = map(project, (
        args.output, args.bundle, args.fixed_evidence, args.micro_evidence, args.silu_fixed_evidence, args.comparison_run))
    assert run.is_relative_to(BASE) and not run.exists() and reference.is_relative_to(BASE)
    manifest, bundle_evidence = bundle_binding(bundle, args.algorithm)
    gm_binding = fixed_binding(study, args.algorithm)
    micro_gate = micro_binding(micro)
    service_sources = declared_sources(SERVICE)
    for name, sha in gm_binding['service_source_sha256'].items():
        if name != PURE:  # only the old entry point is replaced, never its implementation
            assert service_sources.get(name) == sha, 'Frozen GM backbone changed: '+name
    assert not any('vision_cache' in n or 'jpeg_preprocess' in n or 'cpu_pixels' in n for n in service_sources)
    sources = dict(service_sources)
    for name in (Path(__file__).name, 'run_w4a8_next_holdout_replay_20261204.py',
                 'run_w4a8_decode_same100_20261204.py', 'run_w4a8_gm_cache_replay_20261204.py',
                 'run_navigation_latency_study_20261120.py', CLIENT,
                 'replay_w4a8_decode_same100_20261204.py', 'replay_w4a8_same_payload_20261204.py',
                 'audit_w4a8_next_fusion_replay_20261204.py', 'prepare_w4a8_next_holdout_20261204.py',
                 'check_navigation_awq_dart_request.py', 'navigation_awq_dart_preflight.py'):
        sources[name] = digest(ROOT/'checks'/name)
    selection = ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
    assert digest(selection) == gm_binding['selection_sha256']
    fixed_result = silu_study if silu_study.suffix == '.json' else silu_study/'result.json'
    pending = []
    if fixed_result.exists():
        fusion_gate = silu_fixed_binding(fixed_result, args.algorithm)
        assert fusion_gate['model_weights_sha256'] == gm_binding['model_weights_sha256']
        assert fusion_gate['source_sha256'] == service_sources
    else:
        pending.append('SiLU full-model fixed output gate: '+str(fixed_result)); fusion_gate = None
    if (reference/'result.json').exists():
        references, reference_binding = completed_reference(reference, args.algorithm, manifest, bundle_evidence, gm_binding)
        winner_sources = references['candidate']['service_sources_sha256']
        if 'navigation_w4a8_silu_fusion_runtime_20261204.py' in winner_sources:
            for name, sha in service_sources.items():
                if name != SERVICE:
                    assert winner_sources.get(name) == sha, 'Winner has a different fusion/backbone: '+name
    else:
        pending.append('Completed same-twelve-case two-arm replay: '+str(reference)); references = reference_binding = None
    assert not any(n in sys.modules for n in ('torch', 'lmdeploy', 'triton'))
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked', gpu_started=False, ready_for_execute=not pending, pending=pending,
            requests=len(manifest['entries']), cases=manifest['episodes'], service=SERVICE,
            bundle_binding=bundle_evidence, source_sha256=sources), ensure_ascii=False)); return
    assert not pending, '; '.join(pending)
    handles=[]; created=False; child=sampler=client_process=None; memory_stream=None
    try:
        for name in LOCKS:
            handle=(ROOT/name).open('a+')
            try: fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BaseException: handle.close(); raise
            handles.append(handle)
        active=subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
        assert not active, 'Other GPU compute: '+active
        assert_sources(sources)
        for name, sha in reference_binding['files_sha256'].items(): assert digest(project(name)) == sha
        run.mkdir(parents=True); created=True
        signal.signal(signal.SIGTERM, stop)
        for name, sha in sources.items():
            path=run/'source_snapshot'/name; path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/'checks'/name, path); assert digest(path) == sha
        save(run/'protocol.json', dict(created_utc=utc(), algorithm=args.algorithm, arms_started=['pure_silu'],
            source_sha256=sources, fixed_binding=gm_binding, fusion_binding=fusion_gate, micro_binding=micro_gate,
            bundle_binding=bundle_evidence, reference_binding=reference_binding,
            generation=dict(temperature=.3, top_p=.95, max_tokens=512, seed=7, natural_eos=True, return_token_ids=True),
            timing_start=2, timing_end_exclusive=2+len(manifest['entries']),
            case_reset='Same frozen client writes each case epoch; pure service has no image caches and ignores it',
            scope='Twelve cases, at most twelve consecutive frozen requests each; no closed-loop navigation or SR/SPL',
            limitation='Pure arm follows completed baseline/winner runs, without renewed baseline or counterbalancing; temporal effects are not eliminated'))
        save(run/'ownership.json', dict(controller_pid=os.getpid(), locks=list(LOCKS), created_utc=utc()))
        save(run/'status.json', dict(status='running', arm='pure_silu', utc=utc()))
        directory=run/'00_pure_silu'; service=directory/'service'; service.mkdir(parents=True)
        plan=[dict(phase='input_warmup', sample=s, tokens=0, repeat=0) for s in (0, 1)]
        plan += [dict(phase='measured_payload', episode_id=e['episode_id'], step=e['step']) for e in manifest['entries']]
        plan += [dict(phase='flush', sample=0, tokens=0, repeat=0)]
        save(service/'request_plan.json', plan)
        command=[fixed.PYTHON, '-B', '-u', str(ROOT/'checks'/SERVICE), '--algorithm', args.algorithm,
            '--decode-mode', MODE, '--silu-mode', 'fused_silu_a8', '--selection', str(selection),
            '--micro-evidence', str(micro), '--run-dir', str(service), '--port', str(args.port)]
        env={k:v for k,v in os.environ.items() if not k.startswith('PROJECT2_')}
        env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', LIBGL_ALWAYS_SOFTWARE='1')
        env['PATH']='/usr/lib/wsl/lib:'+env.get('PATH', ''); env.pop('DISPLAY', None); env.pop('CUDA_VISIBLE_DEVICES', None)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); probe.bind(('127.0.0.1', args.port))
        with (directory/'service_console.log').open('x') as console:
            child=subprocess.Popen(command, cwd=ROOT, env=env, stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
        save(directory/'ownership.json', dict(pid=child.pid, process_group=child.pid, argv=command, port=args.port))
        model='navigation-repair-'+args.algorithm+'_w4a8'; deadline=time.monotonic()+args.startup_timeout
        while True:
            assert child.poll() is None, 'Service died during startup'
            try:
                with fixed.OPENER.open(f'http://127.0.0.1:{args.port}/v1/models', timeout=3) as response:
                    assert json.load(response)['data'][0]['id'] == model
                break
            except OSError:
                assert time.monotonic() < deadline, 'Startup timeout'; time.sleep(2)
        launch, effective=audit_fusion_launch(service, dict(gm_binding, service_source_sha256=service_sources))
        assert not any(k in launch for k in ('vision_cache_contract', 'jpeg_preprocess_contract', 'cpu_pixel_contract'))
        payloads={s:json.loads(fixed.prepare_input(1., s, 'navigation')[-1]) for s in (0, 1)}
        warm=[]
        for sample in (0, 1):
            value=fixed.request(args.port, model, dict(phase='input_warmup', sample=sample, tokens=0, repeat=0), payloads, 'nonstream', 0.)
            assert value['response']['choices'][0]['finish_reason'] == 'stop'
            warm.append(value); save(directory/'input_warmups.json', warm)
        memory_stream=(directory/'gpu_samples.csv').open('x')
        sampler=subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits', '--loop-ms=200'], stdout=memory_stream,
            stderr=subprocess.DEVNULL, start_new_session=True)
        command=[fixed.PYTHON, '-B', '-u', str(ROOT/'checks'/CLIENT), str(bundle), str(service), str(args.port), str(directory/'replay')]
        with (directory/'client_console.log').open('x') as console:
            client_process=subprocess.Popen(command, cwd=ROOT, env=env, stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
        save(directory/'client_ownership.json', dict(pid=client_process.pid, process_group=client_process.pid, argv=command))
        while client_process.poll() is None:
            assert child.poll() is None, 'Service died during replay'; time.sleep(.2)
        assert client_process.returncode == 0, 'Replay failed'
        fixed.stop_owned(sampler); sampler=None; memory_stream.close(); memory_stream=None
        save(directory/'tail_request.json', fixed.request(args.port, model, dict(phase='flush', sample=0, tokens=0, repeat=0), payloads, 'nonstream', 0.))
        client_result=read(directory/'replay/result.json')
        assert client_result == dict(requests=len(manifest['entries']), cases=manifest['episodes'], status='complete', token_observation='message.gen_tokens')
        rows=records(directory/'replay/requests.jsonl')
        assert [(r['episode_id'], r['step']) for r in rows] == [(e['episode_id'], e['step']) for e in manifest['entries']]
        assert all(r['finish_reason'] == 'stop' for r in rows)
        augment_rows(service, rows, 2, MODE)
        # SiLU receipts flush when the next request starts. The last smoke's
        # checks ran immediately, but its receipt was not yet present at response.
        save(directory/'excluded_fusion_gate.json', audit_numeric(service, 'fused_silu_a8'))
        fusion_receipts=verify_fusion_requests(service, rows)
        memory=[float(line.split(',')[1]) for line in (directory/'gpu_samples.csv').read_text().splitlines() if len(line.split(',')) >= 3]
        assert memory
        forwards=sum(r['actual_decode_forwards'] for r in rows)
        phases={name:dict(mean_ms=statistics.fmean(r[name] for r in rows), p50_ms=fixed.quantile([r[name] for r in rows], .5),
                         p95_ms=fixed.quantile([r[name] for r in rows], .95)) for name in PHASES}
        phases.update(actual_decode_forwards=forwards, decode_with_logits_ms_per_actual_forward=sum(r['decode_with_logits_total_ms'] for r in rows)/forwards)
        pure=dict(status='complete', arm='pure_silu', fusion_receipts=fusion_receipts, request_rows=rows, requests=len(rows),
            **latency(rows), sampled_whole_card_peak_mib=max(memory), phases=phases, memory_window=MEMORY_WINDOW,
            timing_start=2, timing_end_exclusive=2+len(rows), engine=launch['engine'], recipe=launch['recipe'],
            effective_execution=effective, model_weights_sha256=launch['model_weights_sha256'],
            service_sources_sha256=launch['sources_sha256'], source_directory=directory.relative_to(ROOT).as_posix())
        save(directory/'result.json', pure)
        equivalent_engine(references['baseline'], pure); equivalent_engine(pure, references['candidate'])
        comparisons=dict(baseline_to_pure=pairwise(references['baseline'], pure),
                         pure_to_winner=pairwise(pure, references['candidate']),
                         baseline_to_winner=pairwise(references['baseline'], references['candidate']))
        passed=all(r['output_equivalence_passed'] for r in comparisons.values())
        total=comparisons['baseline_to_winner']['mean_paired_saved_s']
        kernel=comparisons['baseline_to_pure']['mean_paired_saved_s']
        remaining=comparisons['pure_to_winner']['mean_paired_saved_s']
        assert math.isclose(kernel+remaining, total, abs_tol=1e-12)
        winner_has_fusion='navigation_w4a8_silu_fusion_runtime_20261204.py' in references['candidate']['service_sources_sha256']
        attribution=dict(mean_baseline_to_winner_saved_s=total, mean_baseline_to_pure_saved_s=kernel,
            mean_pure_to_winner_saved_s=remaining, pure_share_of_total_mean_saved_percent=100*kernel/total if total>0 else None,
            winner_contains_same_fusion=winner_has_fusion,
            baseline_kind='Already optimized group-major BN16 W4A8; baseline_to_pure measures incremental SiLU/A8 fusion only, not total quantization or earlier GM Decode benefit',
            interpretation='Descriptive paired latency differences only; sequential runs do not isolate causal contributions. If winner omits fusion, pure_to_winner is an alternative comparison, not an additive implementation component.')
        assert_sources(sources)
        for name, sha in reference_binding['files_sha256'].items(): assert digest(project(name)) == sha
        assert digest(bundle/'manifest.json') == bundle_evidence['manifest_sha256']
        save(run/'result.json', dict(status='complete', algorithm=args.algorithm, pure_session=pure,
            comparison_source=reference_binding, comparisons=comparisons, attribution=attribution,
            output_equivalence_passed=passed, completed_utc=utc(),
            scope='Same twelve cases and frozen consecutive requests; actual Token IDs and UTF-8 output bytes; no new SR/SPL or closed-loop trajectories',
            phase_note='Prefill and Decode each include their output Logits; language Prefill is a subset of model Prefill; Decode per-forward uses actual forward count',
            limitation='One pure arm after completed reference arms; no repeated baseline or reversed order, so temporal drift and interaction effects remain'))
        save(run/'status.json', dict(status='complete', output_equivalence_passed=passed, utc=utc()))
        print(json.dumps(dict(status='complete', output_equivalence_passed=passed,
            baseline_to_pure_p50_percent=comparisons['baseline_to_pure']['p50_reduction_percent'],
            pure_to_winner_p50_percent=comparisons['pure_to_winner']['p50_reduction_percent'])), flush=True)
    except BaseException as error:
        if created:
            save(run/'failure.json', dict(error=repr(error), traceback=traceback.format_exc(), utc=utc()))
            save(run/'status.json', dict(status='failed', utc=utc()))
        raise
    finally:
        for process in (client_process, sampler, child): fixed.stop_owned(process)
        if memory_stream is not None: memory_stream.close()
        if created: save(run/'cleanup.json', dict(completed_utc=utc(), owned_service_pid=child.pid if child else None))
        for handle in reversed(handles): fcntl.flock(handle, fcntl.LOCK_UN); handle.close()


if __name__ == '__main__':
    main()
