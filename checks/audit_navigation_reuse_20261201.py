"""Read-only CPU audit of historical cohorts for the 2026-12-01 new-system study.

Never imports experimental services, torch, simulator code, or process control.
Only new audit/report files are written. Original evidence is never changed.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/navigation_reuse_audit_20261201.json'
EVIDENCE = ROOT / 'reports/navigation_reuse_evidence_20261201'
HASHES = {}
EXPECTED_ENGINE = dict(dtype='float16', tp=1, dp=1, max_batch_size=1,
    session_len=4096, max_prefill_token_num=3072, prefill_interval=2,
    num_gpu_blocks=64, block_size=64, num_cpu_blocks=0,
    enable_prefix_caching=False, eager_mode=False, enable_microbatch=False,
    distributed_executor_backend='uni', enable_mp_engine=False, quant_policy=0)
POLICY_KEYS = ('dataset', 'split', 'dataset_path', 'max_episode_steps',
    'success_distance_m', 'step_size_m', 'turn_deg', 'rgb_hw', 'camera_height_m',
    'hfov_deg', 'renderer', 'output_actions', 'temperature', 'top_p',
    'max_tokens', 'seed', 'invalid_output_policy', 'model_inputs',
    'source_annotation_sha256', 'horizon_note', 'action_parser', 'scene_files',
    'model_revision', 'author_policy_revision', 'author_policy_sha256',
    'source_full_annotation_sha256')


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def digest(path):
    path = Path(path)
    key = rel(path)
    if key not in HASHES:
        with path.open('rb') as f:
            HASHES[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    return HASHES[key]


def read(path):
    path = Path(path)
    digest(path)
    return json.loads(path.read_text(encoding='utf8'))


def percentile(values, p):
    values = sorted(values)
    i = (len(values) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def stats(values):
    return dict(n=len(values), p50=statistics.median(values), p95=percentile(values, .95))


def pairs(manifest):
    ids = list(map(str, manifest['episodes']))
    assert len(ids) == len(set(ids))
    return dict(zip(ids, map(str, manifest['trajectory_ids']), strict=True))


def check_equal(actual, expected, label):
    assert actual == expected, (label, actual, expected)


def timing(service, index, row):
    path = service / f'timing_{index:03d}.json'
    value = read(path)
    check_equal(value['index'], index, str(path))
    steps = value['steps']
    first = steps[0]
    check_equal(first['phase'], 'prefill', str(path))
    check_equal(first['rows'], row['usage']['prompt_tokens'], 'prompt count')
    assert first['rows'] <= 3072 and first['execution_mode'] == 'eager'
    dec = steps[1:]
    assert dec and all(s['phase'] == 'decode' and s['rows'] == 1 and s['execution_mode'] == 'replay' for s in dec)
    assert len(steps) >= row['usage']['completion_tokens']
    return dict(timing_file=rel(path), timing_sha256=digest(path),
        prefill_vision_ms=first['timers']['vision']['cuda_interval_ms'],
        prefill_language_ms=first['timers']['language']['cuda_interval_ms'],
        prefill_model_ms=first['timers']['model']['cuda_interval_ms'],
        decode_forwards=len(dec),
        decode_model_total_ms=sum(s['timers']['model']['cuda_interval_ms'] for s in dec))


def check_service(service, group, reference_launch=None):
    launch = read(service / 'launch.json')
    effective = read(service / 'effective_inprocess_engine.json')
    check_equal(launch['group'], group, 'group')
    assert effective['native_engine_observed']
    assert effective['executor_class'].endswith('.UniExecutor')
    assert effective['graph_or_model_class'].endswith('.CUDAGraphRunner')
    for key, expected in EXPECTED_ENGINE.items():
        check_equal(effective['effective_engine_config'][key], expected, key)
    source_checks = {}
    for name, expected in launch['sources_sha256'].items():
        path = ROOT / 'checks' / Path(name).name
        check_equal(digest(path), expected, 'runtime source: ' + name)
        source_checks[rel(path)] = expected
    if reference_launch:
        for key in ('model_weights_sha256', 'model_config_sha256', 'versions', 'recipe'):
            check_equal(launch[key], reference_launch[key], key)
        for name in set(launch['sources_sha256']) & set(reference_launch['sources_sha256']):
            check_equal(launch['sources_sha256'][name], reference_launch['sources_sha256'][name], name)
    repair = read(service / 'repair_execution_audit.json')
    assert repair['native_forward'] and repair['formal_online_autotune'] is False
    check_equal(repair['activation_bits'], 16, 'A16')
    runtime = read(next(service.glob('runtime_init_*.json')))
    assert runtime['keep_ratio'] == 1.0
    assert runtime['native_forward_without_stage2_state'] is True
    if 'token' in launch:
        assert launch['token'] == 'none' and launch['keep_ratio'] == 1.0 and launch['graph'] == 'on'
        assert runtime['token_method'] == 'none' and runtime['token_keep_ratio'] == 1.0
    else:
        check_equal(launch['candidate_environment'], dict(PROJECT2_LATENCY_EXECUTOR='uni',
            PROJECT2_LATENCY_PREFILL_INTERVAL='2', PROJECT2_LATENCY_INPROCESS='1'), 'extra system modifiers')
    table = repair['frozen_launch_table']
    if group != 'fp16':
        original = ROOT / f'logs/navigation_repair_20261112/initial_sequence_v1/w4_screens/{group}/service/repair_execution_audit.json'
        check_equal(table['frozen_table_source']['sha256'], digest(original), 'frozen quantization table')
        assert table['frozen'] and table['runtime_autotuning_allowed'] is False
        assert table['model_weights_sha256'] == launch['model_weights_sha256']
    return dict(service=rel(service), effective_receipt=rel(service / 'effective_inprocess_engine.json'),
        model_weights_sha256=launch['model_weights_sha256'], model_config_sha256=launch['model_config_sha256'],
        model_path=launch['recipe']['model'], versions=launch['versions'],
        effective_engine={k:effective['effective_engine_config'][k] for k in EXPECTED_ENGINE},
        requested_enable_mp_engine=launch['engine']['enable_mp_engine'],
        effective_enable_mp_engine=effective['effective_engine_config']['enable_mp_engine'],
        runtime_sources_verified=len(source_checks), token_compression=False,
        table_source_sha256=table['frozen_table_source']['sha256'] if table else None)


def audit_batch(folder, service, audit_file, target, base, annotations):
    manifest = read(folder / 'manifest.json')
    audited = read(audit_file)
    summary = read(folder / 'summary.json')
    provenance = read(folder / 'provenance.json')
    check_equal(summary['status'], 'complete', 'summary')
    check_equal(digest(folder / 'manifest.json'), audited['manifest_sha256'], 'manifest checksum')
    check_equal(digest(folder / 'system_prompt.txt'), provenance['system_prompt_sha256'], 'system prompt')
    for key in POLICY_KEYS:
        check_equal(manifest[key], base[key], 'policy ' + key)
    for name, expected in provenance['scripts'].items():
        check_equal(digest(ROOT / 'checks' / name), expected, 'policy source ' + name)
    roster = pairs(manifest)
    assert all(target[eid] == tid for eid, tid in roster.items())
    check_equal({str(ep['episode_id']):str(ep['trajectory_id']) for ep in summary['episodes']}, roster, 'summary roster')
    index = audited['timing_start']
    warmups = read(folder / 'warmups.json')
    assert len(warmups) == 2
    for row in warmups:
        assert row['model_called'] and not row['error']
        timing(service, index, row)
        index += 1
    requests, cases = [], []
    for episode in summary['episodes']:
        eid = str(episode['episode_id'])
        path = folder / ('episode_' + eid) / 'steps.jsonl'
        check_equal(digest(path), audited['step_files_sha256'][rel(path)], 'step evidence')
        lines = path.read_text(encoding='utf8').splitlines()
        rows = [json.loads(line) for line in lines]
        assert len(rows) == episode['steps'] <= 400
        annotation = annotations[eid]
        check_equal(str(annotation['trajectory_id']), roster[eid], 'annotation trajectory')
        assert all(math.isclose(a,b,abs_tol=1e-6) for a,b in zip(rows[0]['before']['position'], annotation['start_position']))
        assert annotation['instruction']['instruction_text'] in ' '.join(rows[0]['request_text'])
        first_index = index
        for step, row in enumerate(rows):
            assert row['step'] == step and str(row['episode_id']) == eid
            assert type(row['model_called']) is bool
            assert not row['error'], ('unexpected error', path, step, row['error'])
            if row['model_called']:
                assert row['finish_reason'] == 'stop' and isinstance(row['raw'], str)
                assert math.isfinite(row['model_request_s']) and row['model_request_s'] > 0
                assert 2 <= row['image_count'] <= 9
                requests.append(dict(episode_id=eid, trajectory_id=roster[eid], step=step,
                    steps_file=rel(path), steps_sha256=digest(path),
                    http_s=row['model_request_s'], output_tokens=row['usage']['completion_tokens'],
                    prompt_tokens=row['usage']['prompt_tokens'], **timing(service, index, row)))
                index += 1
            else:
                assert row['model_request_s'] == 0
        success = int(rows[-1]['action'] == 'STOP' and episode['terminal_stop_source'] == 'model'
            and episode['metrics']['distance_to_goal'] < 3)
        spl = success * episode['start_distance_m'] / max(episode['start_distance_m'], episode['path_length_m'])
        assert math.isclose(spl, episode['metrics']['spl'], abs_tol=1e-5)
        source_ep = read(folder / ('episode_' + eid) / 'result.json')
        check_equal(source_ep, episode, 'case result')
        cases.append(dict(episode_id=eid, trajectory_id=roster[eid], success=success, spl=spl,
            steps=len(rows), actual_model_calls=index-first_index,
            source_result=rel(folder / ('episode_' + eid) / 'result.json'),
            source_steps=rel(path), steps_sha256=digest(path),
            timing_first_actual=first_index, timing_end_exclusive=index,
            terminal_stop_source=episode['terminal_stop_source']))
    check_equal(index, audited['timing_end_exclusive'], 'timing coverage')
    check_equal(len(requests), audited['actual_model_calls'], 'request count')
    check_equal(sum(c['success'] for c in cases), audited['success_count'], 'success count')
    assert math.isclose(sum(c['spl'] for c in cases) / len(cases), audited['spl'], abs_tol=1e-12)
    times = [r['http_s'] for r in requests]
    assert math.isclose(statistics.median(times), audited['request_median_s'], abs_tol=1e-12)
    assert math.isclose(percentile(times, .95), audited['request_p95_s'], abs_tol=1e-12)
    memory_path = folder / 'gpu_samples.csv'
    digest(memory_path)
    memory = [(line[0], float(line[1])) for line in csv.reader(memory_path.read_text(encoding='utf8').splitlines())]
    check_equal(max(v for _, v in memory), audited['sampled_whole_card_peak_mib'], 'memory peak')
    return dict(source=rel(folder), audit_source=rel(audit_file), case_count=len(cases),
        descriptive_metadata_differences={k:dict(source=manifest.get(k), target=base.get(k)) for k in
            ('version','scope','selection','backend','differences_from_author_benchmark') if manifest.get(k) != base.get(k)},
        actual_model_calls=len(requests), source_manifest_sha256=digest(folder / 'manifest.json'),
        timing_first_warmup=audited['timing_start'], timing_first_actual=audited['timing_start']+2,
        timing_end_exclusive=index,
        memory=dict(source=rel(memory_path), sha256=digest(memory_path),
            samples=len(memory), first_sample=memory[0][0], last_sample=memory[-1][0],
            peak_mib=max(v for _,v in memory), requested_interval_ms=200,
            window='Evaluator start before environment initialization through all cases/end; includes two evaluator warmups; excludes service startup and controller tail request'),
        cases=cases), requests


def aggregate(batches, requests):
    cases = [c for b in batches for c in b['cases']]
    assert len({c['episode_id'] for c in cases}) == len(cases)
    forwards = sum(r['decode_forwards'] for r in requests)
    return dict(case_count=len(cases), success_count=sum(c['success'] for c in cases),
        sr=sum(c['success'] for c in cases)/len(cases), spl=sum(c['spl'] for c in cases)/len(cases),
        actual_model_calls=len(requests),
        prompt_tokens=sum(r['prompt_tokens'] for r in requests),
        completion_tokens=sum(r['output_tokens'] for r in requests),
        http_seconds=stats([r['http_s'] for r in requests]),
        sampled_whole_card_peak_mib=max(b['memory']['peak_mib'] for b in batches),
        vision_prefill_ms=stats([r['prefill_vision_ms'] for r in requests]),
        language_prefill_ms=stats([r['prefill_language_ms'] for r in requests]),
        model_prefill_ms=stats([r['prefill_model_ms'] for r in requests]),
        actual_decode_forwards=forwards,
        decode_model_ms_per_actual_forward=sum(r['decode_model_total_ms'] for r in requests)/forwards,
        decode_per_request_mean_ms=stats([r['decode_model_total_ms']/r['decode_forwards'] for r in requests]),
        error_count=0, cases=cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-weight-files', action='store_true')
    args = parser.parse_args()
    base = read(ROOT / 'data/baseline/navigation_repair_20261112/subset20.json')
    remaining = read(ROOT / 'data/baseline/navigation_repair_20261112/remaining80.json')
    target = pairs(base) | pairs(remaining)
    assert len(target) == 100 and not (pairs(base).keys() & pairs(remaining).keys())
    ordered100 = ROOT / 'data/baseline/navigation_quant_20261201/same100.json'
    if ordered100.exists():
        check_equal(pairs(read(ordered100)), target, 'new independent manifest roster')
        target = pairs(read(ordered100))
    for group in ('awq', 'gptq'):
        historical = read(ROOT / f'reports/navigation_repair_20261114_continuation_{group}_w4a8_100.json')
        check_equal({str(e['episode_id']):str(e['trajectory_id']) for e in historical['episodes']}, target, 'historical100 roster')
    annotation_path = ROOT / base['dataset_path'].format(split=base['split'])
    check_equal(digest(annotation_path), base['source_annotation_sha256'], 'annotation bytes')
    with gzip.open(annotation_path, 'rt', encoding='utf8') as f:
        annotations = {str(e['episode_id']):e for e in json.load(f)['episodes']}
    EVIDENCE.mkdir(exist_ok=True)
    combo_path = ROOT / 'checks/navigation_combo_runtime_20261126.py'
    combo_tree = ast.parse(combo_path.read_text(encoding='utf8'))
    combo_class = next(n for n in combo_tree.body if isinstance(n,ast.ClassDef) and n.name == 'NavigationComboModel')
    methods = {n.name:n for n in combo_class.body if isinstance(n,ast.FunctionDef)}
    combo_none_semantics = dict(source=rel(combo_path), sha256=digest(combo_path),
        inspected_method_lines={name:methods[name].lineno for name in ('__init__','forward','update_model_metas','_precision_evidence','_write_json')},
        forward_branch='token none immediately calls super().forward; no extra CUDA operation or compact-decode call in this branch',
        metas_branch='token none immediately calls super().update_model_metas',
        initialization='after parent initialization allocates torch.zeros(1,int64) then returns before compression hooks; 8 payload bytes, allocator reservation may be larger',
        logging='adds token metadata and delegates to same Stage2 JSON writer; inside native model timer no new tensor operator',
        graph='none reaches unchanged parent graph capture/replay path; all measured decode receipts independently verified as replay')
    selected, alternate = {}, {}
    roots = {'fp16':'02_fp16_inprocess2', 'awq_w4a16':'01_awq_w4a16_inprocess2', 'gptq_w4a16':'00_gptq_w4a16_inprocess2'}
    for group, old_name in roots.items():
        old = ROOT / 'logs/navigation_latency_20261120/navigation_native2_v1' / old_name
        old_service = check_service(old / 'service', group)
        old_batch, old_requests = audit_batch(old/'navigation', old/'service', old/'result.json', target, base, annotations)
        assert len(old_batch['cases']) == 20
        alternate[group] = dict(eligible=True, selected=False,
            reason='Use one complete eligible 100-case cohort rather than duplicate or select overlapping outcomes',
            service=old_service, batches=[old_batch], metrics=aggregate([old_batch], old_requests))
        label = group.split('_')[0]
        cohort = ROOT / 'logs/navigation_combo150_20261126/v2/formal' / label
        service = cohort / 'sessions/00/service'
        receipt = check_service(service, group, read(old/'service/launch.json'))
        receipt['current_weight_file_sha256'] = None
        if args.verify_weight_files:
            receipt['current_weight_file_sha256'] = digest(ROOT / receipt['model_path'] / 'model.safetensors')
            check_equal(receipt['current_weight_file_sha256'], receipt['model_weights_sha256'], 'current weight bytes')
        batches, requests = [], []
        for i in range(10):
            batch, request = audit_batch(cohort/f'chunk_{i:02d}', service,
                cohort/f'chunk_{i:02d}.audited.json', target, base, annotations)
            batches.append(batch)
            requests.extend(request)
        check_equal({c['episode_id']:c['trajectory_id'] for b in batches for c in b['cases']}, target, 'selected100 roster')
        evidence_path = EVIDENCE / (group + '_requests.jsonl')
        with evidence_path.open('w', encoding='utf8', newline='\n') as f:
            for request in requests:
                f.write(json.dumps(request, ensure_ascii=False) + '\n')
        selected[group] = dict(eligible=True, selected=True, service=receipt,
            choice_rule='Entire original first ten completed 10-case chunks; target roster selected by identity before reading success, no outcome-based choice',
            batches=batches, metrics=aggregate(batches, requests),
            request_evidence=rel(evidence_path), request_evidence_sha256=digest(evidence_path),
            reusable_episode_ids=list(target), rerun_episode_ids=[])
        print(group, json.dumps({k:v for k,v in selected[group]['metrics'].items() if k not in ('cases',)},ensure_ascii=False),flush=True)
    current_weights = {}
    if args.verify_weight_files:
        precision = read(ROOT / 'setup/navigation-precision-20261110.json')['groups']
        models = {g: v['service']['model_path'] for g,v in selected.items()}
        models.update({g:v['model'] for g,v in precision.items()})
        for group, model_path in models.items():
            path = ROOT / model_path / 'model.safetensors'
            expected = selected['fp16']['service']['model_weights_sha256'] if group == 'fp16' else read(ROOT / model_path / 'conversion_audit.json')['sha256']
            actual = digest(path)
            check_equal(actual, expected, 'current all-group model hash: '+group)
            current_weights[group] = dict(path=rel(path), bytes=path.stat().st_size,
                sha256=actual, conversion_or_fixed_expected_sha256=expected, verified=True,
                config_sha256=digest(ROOT/model_path/'config.json'))
    audit = dict(status='passed', created_utc=datetime.now(timezone.utc).isoformat(),
        scope='CPU-only historical reuse audit; no experiment services or GPU initialized',
        roster=[dict(episode_id=eid, trajectory_id=tid) for eid,tid in target.items()],
        target_cases=100, selected_groups=selected, eligible_unselected20=alternate,
        combo_none_semantics=combo_none_semantics, current_model_weights=current_weights,
        exact_remaining_plan=dict(fp16=[], awq_w4a16=[], gptq_w4a16=[],
            awq_w4a8='Reuse task1 original W4A8 complete100 after final audit',
            gptq_w4a8='Reuse task1 original W4A8 complete100 after final audit',
            awq_w4a4=list(target), awq_w8a16=list(target),
            gptq_w4a4=list(target), gptq_w8a16=list(target)),
        newly_required_case_evaluations_after_task1=400,
        excluded=dict(combo_chunks_10_to_14='Outside target100 roster; not included in metrics or memory',
            historical_repair100='Old system configuration; identity reference only, no historical latency reuse',
            combo_compressed_groups='Token compression prohibited',
            old20_alternate='Eligible but duplicate identities; retain audit, do not pool with selected100'),
        interpretation=[
            'No claim that outcomes equal old20; coherent selected100 is a separate eligible historical execution.',
            'Combo token=none returns directly to NavigationRepairModel in init/forward/update_model_metas; no compact KV/pruning branch. One int64 CUDA scalar is allocated; model tensor operators and frozen W4A16 tables unchanged.',
            'Launch enable_mp_engine=True is overridden by verified native bridge; effective receipt says False and UniExecutor.',
            'All model/source/strategy checks use raw records. HTTP percentiles recomputed from real model_called requests, excluding warmups, queues and flush tail.',
            'Memory is maximum over original evaluator windows including environment initialization/two warmups, sampled whole card at nominal200ms; desktop included. Chunking differs from W4A8 20+80 and may affect observed maxima.',
            'Vision/language/model prefill are separate CUDA event intervals. Model includes vision+language and overhead; do not sum medians. Decode uses model interval and actual forward count, not returned tokens.',
            'Development100 is not an independent final test set. Cross-date desktop/load differences remain a measurement limitation.'
        ], evidence_files_sha256=HASHES)
    REPORT.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# 2026-12-01 新系统九组实验：历史复用审计','',
        '审计通过。FP16、AWQ W4A16、GPTQ W4A16 可各复用组合实验无 Token 压缩参照的前10个完整chunk，共300次同100案例评估。原11月20日各20条也通过审计，但与这100条重叠，不重复计入。', '',
        '选择完整100条同一轮来源，按固定案例身份决定，不按成功/失败筛选。其成员与历史修复100的20+80完全一致。原始案例、请求、计时、有效配置和显存文件都已核验；逐文件SHA见JSON。', '',
        '|组|成功/案例|SR|SPL|HTTP P50/P95秒|整卡采样峰值MiB|', '|---|---:|---:|---:|---:|---:|']
    for group,value in selected.items():
        m=value['metrics'];lines.append(f"|{group}|{m['success_count']}/{m['case_count']}|{m['sr']:.1%}|{m['spl']:.4f}|{m['http_seconds']['p50']:.4f}/{m['http_seconds']['p95']:.4f}|{m['sampled_whole_card_peak_mib']:.0f}|")
    lines += ['', '第二项精确补跑：第一项原 AWQ/GPTQ W4A8 各100条验收后直接复用；AWQ/GPTQ W4A4、W8A16四组各100条仍需新增，共400次。当前审计并不代表第二项已经执行完成。', '',
        '通用配置：有效 inprocess / UniExecutor / interval2 / 完整Prefill3072 / session4096 / batch、TP、DP均1 / KV64×64 / Decode CUDA Graph，禁用前缀缓存与Token压缩，视觉和KV FP16。launch 的 enable_mp_engine=True 已由 effective receipt 核实为False。', '',
        '组合服务 none 分支在初始化、forward和元数据更新时直接回到原 NavigationRepairModel，未执行压缩或compact KV；只多分配1个int64 CUDA标量和日志元信息。W4A16冻结表、共同运行时SHA、模型权重/配置SHA及原作者策略均一致。', '',
        'HTTP基于所有有效真实请求重新计算分位数。显存取前10个chunk各自原始 evaluator 窗口的最大值，包含初始化和两次预热，不含模型启动与控制器tail；采样约200ms，含桌面占用。10×10与W4A8的20+80批次长度不同，应在最终表注明，不能将其解释为精确模型专属显存。', '',
        '视觉、语言Prefill、模型Prefill均有逐请求CUDA事件；模型Prefill含视觉、语言和内部开销，不能把中位数相加。Decode按实际前向次数加权。原始请求索引文件见 reports/navigation_reuse_evidence_20261201/。', '',
        '所有100条属于已有开发集。跨日期系统负载和桌面显存差异仍可能影响速度/显存，不能把通用系统收益全计入量化收益。未宣称本轮100与此前20条输出一致。', '']
    REPORT.with_suffix('.md').write_text('\n'.join(lines),encoding='utf8')
    print('WROTE',rel(REPORT),flush=True)


if __name__ == '__main__':
    main()
