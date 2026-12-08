"""Complete only the missing historical GPTQ W8A16 batch; preserve old evidence."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time
import traceback

from navigation_precision_common import ROOT, PLAN, SOURCES, read, write, digest
import run_navigation_precision_validation as validation
from audit_navigation_precision import audit_service
from collect_navigation_stage2 import collect, percentile
from export_navigation_precision_results import verify_result

GROUP = 'gptq_w8a16'
OUT = ROOT / 'logs/navigation_precision_gptq_w8a16_resume_20261128/v1'
OLD_RUN = ROOT / 'logs/navigation_precision_sequence_20261110'
OLD = OLD_RUN / 'formal/gptq_w8a16_20261112T081125'
REPORT = ROOT / 'reports/navigation_precision_gptq_w8a16_completed_20261128'
MUTEX = threading.RLock()
STOP = threading.Event()
OWNED_GROUPS = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def status(**values):
    with MUTEX:
        for key in ('service_pid', 'active_child_pid'):
            pid = values.get(key)
            if pid and pid not in OWNED_GROUPS:
                try:
                    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                    assert int(fields[2]) == int(fields[3]) == pid
                    OWNED_GROUPS[pid] = fields[19]
                except FileNotFoundError:
                    pass
        path = OUT / 'status.json'
        data = read(path) if path.exists() else {}
        data.update(values, updated_utc=now())
        write(path, data, exclusive=False)


def preflight():
    old_audit = read(OUT / 'old_batch_01_audit.json')
    assert old_audit['passed'] and old_audit['episodes'] == 50
    assert old_audit['infrastructure_errors'] == 0
    assert old_audit['summary_sha256'] == digest(OLD / 'batch_01/summary.json')
    assert old_audit['warmups_sha256'] == digest(OLD / 'batch_01/warmups.json')
    assert old_audit['runtime_before_sha256'] == digest(OLD / 'batch_01/runtime_before.json')
    assert old_audit['launch_sha256'] == digest(OLD / 'service/launch.json')
    for name, expected in old_audit['audit_source_hashes'].items():
        assert digest(ROOT / 'checks' / name) == expected, name
    for name, expected in old_audit['data_source_hashes'].items():
        assert digest(ROOT / name) == expected, name
    for name, expected in old_audit['step_files_sha256'].items():
        assert digest(OLD / 'batch_01' / name.replace('\\', '/')) == expected, name
    for trace in old_audit['traces']:
        for prefix in ('prefill', 'first_decode'):
            assert digest(OLD / 'service' / f"{prefix}_{trace['trace_id']}.json") == trace[prefix + '_sha256']
    launch = audit_service(OLD / 'service', GROUP)
    for name, expected in launch['sources_sha256'].items():
        assert digest(ROOT / 'checks' / name) == expected, name
    snapshots = sorted(OLD_RUN.glob('controller_start_*.json'))
    controller = read(snapshots[-1])
    for name, expected in controller['sources_sha256'].items():
        assert digest(ROOT / 'checks' / name) == expected, name
    assert controller['precision_config_sha256'] == digest(ROOT / 'setup/navigation-precision-20261110.json')
    batches = [read(PLAN / f'source_batch_{i:02d}.json') for i in (1, 2)]
    selection = read(ROOT / 'datasets/navigation_20261110/selection.json')
    assert selection['same100'] == batches[0]['episodes'] + batches[1]['episodes']
    assert len(set(selection['same100'])) == 100
    old_summary = read(OLD / 'batch_01/summary.json')
    assert old_summary['status'] == 'complete' and len(old_summary['episodes']) == 50
    expected = dict(zip(batches[0]['episodes'], batches[0]['trajectory_ids']))
    assert {str(e['episode_id']): str(e['trajectory_id']) for e in old_summary['episodes']} == {
        str(k): str(v) for k, v in expected.items()}
    assert not (OLD / 'batch_02').exists()
    assert not (OLD_RUN / 'results/gptq_w8a16_100.json').exists()
    from importlib.metadata import version
    versions = {name: version(name) for name in ('lmdeploy', 'torch', 'transformers', 'triton')}
    assert all(versions[name] == value for name, value in launch['versions'].items())
    preserved = {str(p.relative_to(ROOT)): digest(p) for p in (
        OLD_RUN / 'status.json', OLD_RUN / 'user_stop_20261112.json',
        ROOT / 'reports/navigation_precision_progress_20261110.json',
        ROOT / 'reports/navigation_precision_progress_20261110.md',
        OLD / 'batch_01/summary.json', OLD / 'service/launch.json')}
    return dict(passed=True, utc=now(), group=GROUP, versions=versions,
        old_audit_file=str((OUT / 'old_batch_01_audit.json').relative_to(ROOT)),
        old_audit_sha256=digest(OUT / 'old_batch_01_audit.json'),
        old_launch_sha256=digest(OLD / 'service/launch.json'),
        original_source_hashes=launch['sources_sha256'],
        controller_source_hashes=controller['sources_sha256'],
        preserved_files=preserved, remaining_cases=batches[1]['episodes'],
        precision_config_sha256=digest(ROOT / 'setup/navigation-precision-20261110.json'),
        recovery_controller_sha256=digest(Path(__file__)),
        authorization='User explicitly requested completing the stopped initial GPTQ W8A16 experiment on 2026-11-28.',
        scope='Original eager/full-prefill3072 implementation; 50 historical cases plus 50 resumed cases; no repair kernels or Token pruning')


def progress_monitor():
    path = OUT / 'execution/batch_02/progress.json'
    while not STOP.wait(15):
        try:
            if path.exists():
                p = read(path)
                completed = int(p.get('completed_episodes', 0))
                status(completed_new_cases=completed, completed_cases=50 + completed,
                    current_episode=p.get('current_episode'), current_step=p.get('current_step'))
        except (OSError, ValueError):
            pass


def cleanup_owned_groups(owner):
    """Signal only process groups created by this controller, including surviving workers."""
    def members(pgid):
        found = {}
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
                if int(fields[2]) == int(fields[3]) == pgid and fields[0] != 'Z':
                    found[int(entry.name)] = fields[19]
            except (OSError, ValueError):
                pass
        return found

    for pgid, original_start in reversed(list(OWNED_GROUPS.items())):
        live = members(pgid)
        if pgid in live and live[pgid] != original_start:
            raise RuntimeError(f'Owned leader identity changed; refusing cleanup for {pgid}')
        for sig, wait_seconds in ((signal.SIGINT, 15), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            if not live:
                break
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                if owner:
                    for process in (owner.child, owner.service_child):
                        if process:
                            process.poll()
                live = members(pgid)
                if not live:
                    break
                time.sleep(.25)
        assert not members(pgid), f'Owned process group remains: {pgid}'
    if owner:
        owner.close()


def batch_metrics(folder):
    summary = read(folder / 'summary.json')
    latencies = []
    for episode in summary['episodes']:
        path = folder / ('episode_' + str(episode['episode_id'])) / 'steps.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        latencies.extend(float(row['model_request_s']) for row in rows if row.get('model_called') is True)
    memory = []
    for line in (folder / 'gpu_samples.csv').read_text().splitlines():
        try:
            memory.append(float(line.split(',')[1]))
        except (ValueError, IndexError):
            pass
    return dict(cases=len(summary['episodes']), actual_model_calls=len(latencies),
        request_median_s=statistics.median(latencies), request_p95_s=percentile(latencies, .95),
        request_total_s=sum(latencies), sampled_whole_card_peak_mib=max(memory))


def publish(result, gates):
    old_progress = read(ROOT / 'reports/navigation_precision_progress_20261110.json')
    report = dict(status='complete', created_utc=now(), group=GROUP, metrics=result,
        preflight=gates, provenance='50 cases from 2026-11-12 plus 50 cases resumed on 2026-11-28; old cancelled snapshot preserved',
        batches=dict(historical=batch_metrics(OLD / 'batch_01'), resumed=batch_metrics(OUT / 'execution/batch_02')))
    write(REPORT.with_suffix('.json'), report)
    labels = {'baseline_fp16': 'FP16 基线', 'awq_w4a16': 'AWQ W4A16', 'awq_w4a4': 'AWQ W4A4',
        'awq_w4a8': 'AWQ W4A8', 'awq_w8a16': 'AWQ W8A16', 'gptq_w4a16': 'GPTQ W4A16',
        'gptq_w4a4': 'GPTQ W4A4', 'gptq_w4a8': 'GPTQ W4A8', 'gptq_w8a16': 'GPTQ W8A16（补齐）'}
    lines = ['# 第三批初版量化精度实验：GPTQ W8A16 补齐记录', '',
        'GPTQ W8A16 已按原冻结模型、代码与 eager＋完整 Prefill 配置补齐同100条。前50条复用11月12日记录，后50条为11月28日续跑；全部经过原审计及独立逐案例重算。原停止快照未覆盖。', '',
        '| 配置 | 案例数 | SR | SPL | 单步HTTP P50/秒 | 单步HTTP P95/秒 | 整卡峰值/MiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in old_progress['rows']:
        m = result if row['group'] == GROUP else row['metrics']
        lines.append(f"| {labels[row['group']]} | {m['case_count']} | {m['sr']*100:.2f}% | {m['spl']:.4f} | {m['request_median_s']:.3f} | {m['request_p95_s']:.3f} | {m['sampled_whole_card_peak_mib']:.0f} |")
    lines += ['',
        '仅GPTQ W8A16这一行新增补齐，其余行来自第三批初版快照。没有混入11月14–16日修复版结果。', '',
        '统计口径：从全部真实HTTP请求重新计算P50/P95，不平均两个批次的分位数；预热与排队动作零秒排除。显存为200ms整卡采样峰值，含桌面与缓存。跨日期续跑的负载与温度可能有变化，不能将小幅时延差视为严格同时间条件下的算法收益。', '',
        'W4A4两组包含严重输出截断/格式错误，失败保留在100条分母内；异常长输出与提前终止使其延迟、显存不能视为同等有效工作量的性能。新增精度使用实验内核，比较不等于纯位宽因果效应。', '',
        'GPTQ W8A16质量错误数：' + str(result['error_count']) + '。实际模型请求总数：' + str(result['actual_model_calls']) + '。', '',
        '[独立复核结果与原始证据](navigation_precision_gptq_w8a16_completed_20261128.json) · [原停止快照](navigation_precision_progress_20261110.md)', '']
    with REPORT.with_suffix('.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))


def run():
    locks = []
    owner = None
    worker = None
    owns_run = False
    try:
        for path in (ROOT / 'logs/navigation_latency_study_20261120.lock', ROOT / 'tmp/navigation_repair_gpu.lock'):
            handle = path.open('a+')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(handle)
        assert not (OUT / 'status.json').exists(), 'Existing recovery attempt requires explicit reviewed continuation'
        assert not (OUT / 'resume_preflight.json').exists(), 'Preserve existing recovery evidence'
        owns_run = True
        gates = preflight()
        write(OUT / 'resume_preflight.json', gates)
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.used,memory.total', '--format=csv,noheader'], text=True).strip()
        write(OUT / 'host_snapshot.json', dict(utc=now(), gpu=gpu, os_release=Path('/etc/os-release').read_text(),
            uname=subprocess.check_output(['uname', '-a'], text=True).strip()))
        status(status='starting', active_group=GROUP, controller_pid=os.getpid(), started_utc=now(),
            completed_cases=50, completed_new_cases=0, planned_cases=100, resume_authorized=True)
        validation.status = status  # Do not mutate the original cancelled RUN/status.json.
        directory = OUT / 'execution'
        directory.mkdir(exist_ok=False)
        owner = validation.OwnedSession(GROUP, directory)
        owner.start()
        current = read(owner.service / 'launch.json')
        previous = read(OLD / 'service/launch.json')
        keys = ['precision_config_sha256', 'recipe', 'model_config_sha256', 'model_weights_sha256',
                'model_bytes', 'conversion_audit_sha256', 'engine_config', 'versions', 'sources_sha256']
        assert all(current[k] == previous[k] for k in keys), 'Historical inference configuration drift'
        status(status='validating', active_step='two_and_nine_image_smoke')
        owner.smoke(0)
        owner.smoke(1)
        assets_path = OUT / 'input_assets_audit.json'
        deadline = time.monotonic() + 900
        while not assets_path.exists():
            status(status='validating', active_step='waiting_for_input_assets_audit')
            if time.monotonic() > deadline:
                raise TimeoutError('Input asset integrity audit not available')
            time.sleep(5)
        assert read(assets_path)['passed'], 'Input assets changed since the historical run'
        status(status='running', active_step='batch_02', validation_passed=True)
        worker = threading.Thread(target=progress_monitor, daemon=True)
        worker.start()
        tail = owner.episode_batch(2)
        STOP.set()
        worker.join()
        status(status='auditing', active_step='independent_same100_verification', completed_cases=100, completed_new_cases=50)
        result = collect(GROUP, [OLD / 'batch_01', tail], 100)
        assert read(tail / 'runtime_audit.json')['passed']
        result.update(cross_date_resume=True, old_cases=50, resumed_cases=50,
            source_hashes={name: digest(ROOT / 'checks' / name) for name in SOURCES},
            audit_files={str(p.relative_to(ROOT)): digest(p) for p in (OUT / 'old_batch_01_audit.json', tail / 'runtime_audit.json')},
            batch_directories=[str((OLD / 'batch_01').relative_to(ROOT)), str(tail.relative_to(ROOT))],
            quality_failures_retained_in_denominator=True)
        result_path = OUT / 'gptq_w8a16_100.json'
        write(result_path, result)
        selection = read(ROOT / 'datasets/navigation_20261110/selection.json')
        annotations = read(ROOT / 'datasets/navigation_20261110/val_unseen150.json')
        trajectories = {str(e['episode_id']): str(e['trajectory_id']) for e in annotations['episodes']}
        verified = verify_result(result_path, selection['same100'], trajectories)
        for name, expected in gates['preserved_files'].items():
            assert digest(ROOT / name) == expected, 'Historical evidence modified: ' + name
        preflight()
        write(OUT / 'independent_verification.json', dict(passed=True, utc=now(), cases=100,
            original_evidence_unchanged=True, result_sha256=digest(result_path)))
        publish(verified, gates)
        status(status='complete', active_step=None, completed_utc=now(), all_audits_passed=True,
            report=str(REPORT.with_suffix('.md').relative_to(ROOT)), metrics={key: result[key] for key in (
                'success_count', 'sr', 'spl', 'request_median_s', 'request_p95_s', 'sampled_whole_card_peak_mib', 'error_count')})
        print('HISTORICAL_GPTQ_W8A16_SAME100_COMPLETE', result['success_count'], flush=True)
    except BaseException as error:
        if owns_run:
            status(status='failed', error=repr(error), traceback=traceback.format_exc(), partial_outputs_preserved=True)
        raise
    finally:
        STOP.set()
        if worker:
            worker.join(timeout=20)
        try:
            if owns_run:
                cleanup_owned_groups(owner)
                status(owned_process_groups_released=True, cleanup_utc=now())
        finally:
            for handle in reversed(locks):
                handle.close()


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'Signal {signum}; retain partial results')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        gates = preflight()
        print(json.dumps({'passed': gates['passed'], 'remaining_cases': len(gates['remaining_cases']), 'versions': gates['versions']}))
    else:
        assert OUT.is_dir()
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        run()
