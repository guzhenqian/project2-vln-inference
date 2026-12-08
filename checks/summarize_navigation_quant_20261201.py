"""CPU-only evidence aggregation for the frozen same100 quantization studies.

Never discovers arbitrary successful attempts: stage1 accepts only the four
explicit historical20 sources and new chunk/accepted.json receipts. Quantiles
are recomputed from raw real HTTP requests, and stage timings from raw CUDA
event receipts. This file does not launch inference or modify prior evidence.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

from navigation_precision_quality import verify_step

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'logs/navigation_w4a8_opt_20261130/navigation20_v1'
DEFAULT_RUN = ROOT / 'logs/navigation_quant_20261201'
DEFAULT_REPORT = ROOT / 'reports/navigation_w4a8_same100_20261201'
LABELS = ('awq_old_w4a8', 'awq_candidate', 'gptq_old_w4a8', 'gptq_candidate')
ENGINE = dict(dtype='float16', tp=1, dp=1, session_len=4096, max_batch_size=1,
              max_prefill_token_num=3072, num_gpu_blocks=64, block_size=64,
              prefill_interval=2, eager_mode=False, enable_prefix_caching=False,
              enable_microbatch=False, quant_policy=0, distributed_executor_backend='uni')
POLICY_FIELDS = ('temperature', 'top_p', 'max_tokens', 'seed', 'max_episode_steps',
                 'success_distance_m', 'step_size_m', 'turn_deg', 'rgb_hw',
                 'camera_height_m', 'hfov_deg', 'model_inputs', 'output_actions',
                 'action_parser', 'dataset_path', 'split', 'author_policy_sha256')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def project_path(value):
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (ROOT/path).resolve()
    assert path.is_relative_to(ROOT) and path.name.lower() != 'server.md', path
    return path


def quantile(values, fraction):
    ordered = sorted(values)
    assert ordered and all(math.isfinite(v) for v in ordered)
    index = (len(ordered)-1)*fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(index-lo)


def distribution(values):
    return dict(n=len(values), p50=statistics.median(values), p95=quantile(values, .95),
                p99=quantile(values, .99), minimum=min(values), maximum=max(values), mean=statistics.mean(values))


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9), (a, b)


def trajectory(rows):
    first = rows[0]
    assert first['model_called']
    initial = dict(request_text=first['request_text'], request_image_sha256=first['request_image_sha256'],
                   image_count=first['image_count'], prompt_tokens=first['usage']['prompt_tokens'])
    semantic = [{key:r.get(key) for key in ('step','action','raw','error','model_called','finish_reason',
        'usage','request_text','request_image_sha256','image_count','before','after','metrics')} for r in rows]
    return dict(initial_input=initial, initial_input_sha256=object_sha(initial),
        action_sequence_sha256=object_sha([r['action'] for r in rows]),
        model_outputs_sha256=object_sha([r['raw'] for r in rows if r['model_called']]),
        complete_semantic_trajectory_sha256=object_sha(semantic), primitive_actions=len(rows),
        model_requests=sum(r['model_called'] for r in rows))


def phase_row(service, index, usage):
    path = service/f'timing_{index:03d}.json'
    data = read(path)
    assert data['index'] == index
    prefill, decodes = data['steps'][0], data['steps'][1:]
    assert prefill['phase'] == 'prefill' and prefill['rows'] == usage['prompt_tokens'] <= 3072
    assert decodes and all(s['phase'] == 'decode' and s['rows'] == 1 and
                           s['execution_mode'] == 'replay' for s in decodes)
    assert len(data['steps']) >= usage['completion_tokens']
    row = dict(timing_index=index, timing_source=rel(path), timing_sha256=sha(path),
        vision_ms=prefill['timers']['vision']['cuda_interval_ms'],
        language_prefill_ms=prefill['timers']['language']['cuda_interval_ms'],
        model_prefill_ms=prefill['timers']['model']['cuda_interval_ms'],
        decode_forwards=len(decodes),
        decode_total_ms=sum(s['timers']['model']['cuda_interval_ms'] for s in decodes),
        completion_tokens=usage['completion_tokens'], prompt_tokens=usage['prompt_tokens'])
    assert all(math.isfinite(row[k]) and row[k] > 0 for k in
               ('vision_ms','language_prefill_ms','model_prefill_ms','decode_total_ms'))
    return row


def summarize_rows(cases, requests):
    """Generic aggregate API for stage2; inputs must already be audited."""
    assert cases and requests
    forwards = sum(r['decode_forwards'] for r in requests)
    return dict(case_count=len(cases), success_count=sum(c['success'] for c in cases),
        sr=sum(c['success'] for c in cases)/len(cases), spl=statistics.mean(c['spl'] for c in cases),
        failed_case_ids=[c['episode_id'] for c in cases if not c['success']],
        actual_model_calls=len(requests), completion_tokens=sum(r['completion_tokens'] for r in requests),
        prompt_tokens=sum(r['prompt_tokens'] for r in requests),
        http_s=distribution([r['http_s'] for r in requests]), request_total_s=sum(r['http_s'] for r in requests),
        error_count=sum(c['errors'] for c in cases),
        phases={k:distribution([r[k] for r in requests]) for k in
                ('vision_ms','language_prefill_ms','model_prefill_ms')},
        actual_decode_forwards=forwards, decode_total_ms=sum(r['decode_total_ms'] for r in requests),
        decode_ms_per_actual_forward=sum(r['decode_total_ms'] for r in requests)/forwards,
        decode_request_mean_ms=distribution([r['decode_total_ms']/r['decode_forwards'] for r in requests]))


def audit_batch(result_path, origin, navigation_path=None, service_path=None):
    """Reconstruct one complete evaluator window; reusable by stage2 reporting."""
    result_path = project_path(result_path)
    raw = read(result_path)
    own = result_path.parent
    folder = project_path(navigation_path) if navigation_path else own/'navigation'
    service = project_path(service_path) if service_path else own/'service'
    manifest, summary, launch = read(folder/'manifest.json'), read(folder/'summary.json'), read(service/'launch.json')
    assert raw['status'] == summary['status'] == 'complete'
    identity = dict(zip(map(str, manifest['episodes']), map(str, manifest['trajectory_ids'])))
    assert len(identity) == len(manifest['episodes']) == summary['episode_count'] == raw['case_count']
    assert set(identity) == {str(e['episode_id']) for e in summary['episodes']}
    reference = read(ROOT/'data/baseline/navigation_repair_20261112/subset20.json')
    assert all(manifest[k] == reference[k] for k in POLICY_FIELDS)
    effective = read(service/'effective_inprocess_engine.json')
    assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
    assert effective['effective_engine_config']['enable_mp_engine'] is False
    assert all(effective['effective_engine_config'][k] == v for k,v in ENGINE.items())
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    assert read(service/'execution_audit.json')['first_native_forward_verified']
    if raw.get('model_weights_sha256'):
        assert raw['model_weights_sha256'] == launch['model_weights_sha256']
    source_hashes = raw.get('source_sha256', raw.get('source_hashes'))
    if source_hashes:
        assert source_hashes == launch['sources_sha256']
    warmups = read(folder/'warmups.json')
    assert len(warmups) == 2
    index = raw['timing_start']
    for row in warmups:
        verify_step(row)
        assert not row.get('error')
        phase_row(service, index, row['usage'])
        index += 1
    first_actual = index
    requests, cases, trajectories = [], [], {}
    original_cases = {str(c['episode_id']):c for c in raw['episodes']}
    candidate = raw.get('session', {}).get('arm') == 'candidate'
    for ep in summary['episodes']:
        eid = str(ep['episode_id'])
        assert str(ep['trajectory_id']) == identity[eid]
        steps_path = folder/f'episode_{eid}'/'steps.jsonl'
        rows = [json.loads(line) for line in steps_path.read_text(encoding='utf-8').splitlines()]
        assert rows and len(rows) == ep['steps'] and all(r['step'] == i for i,r in enumerate(rows))
        if rel(steps_path) in raw.get('step_files_sha256', {}):
            assert sha(steps_path) == raw['step_files_sha256'][rel(steps_path)]
        case_requests = []
        for row in rows:
            verify_step(row)
            if not row['model_called']:
                continue
            request = phase_row(service, index, row['usage'])
            request.update(episode_id=eid, step=row['step'], http_s=row['model_request_s'],
                           origin=origin, batch_source=rel(result_path), error=row.get('error'))
            if candidate:
                receipt_path = service/f'w4a8_opt_execution_{index:03d}.json'
                receipt = read(receipt_path)
                assert receipt['index'] == index
                assert receipt['candidate_prefill_module_count'] == receipt['old_decode_capture_module_count'] == 144
                assert receipt['python_projection_calls_by_route'].get('candidate_prefill') == 144
                assert not receipt['python_projection_calls_by_route'].get('old_prefill_fallback', 0)
                assert not receipt['unexpected_capture_calls'] and receipt['compile_cache_unchanged']
                assert receipt['prefill_rows'] == [row['usage']['prompt_tokens']]
                request.update(candidate_receipt=rel(receipt_path), candidate_receipt_sha256=sha(receipt_path))
            requests.append(request)
            case_requests.append(request)
            index += 1
        final = rows[-1]
        success = int(final['action'] == 'STOP' and ep['terminal_stop_source'] == 'model'
                      and not final.get('error') and ep['metrics']['distance_to_goal'] < 3)
        spl = success*ep['start_distance_m']/max(ep['start_distance_m'], ep['path_length_m'])
        original = original_cases[eid]
        assert original['success'] == success
        close(original['spl'], spl)
        t = trajectory(rows)
        if eid in raw.get('trajectory_evidence', {}):
            assert t == raw['trajectory_evidence'][eid], ('trajectory changed', eid)
        trajectories[eid] = t
        cases.append(dict(episode_id=eid, trajectory_id=identity[eid], success=success, spl=spl,
            steps=len(rows), actual_model_calls=len(case_requests), errors=sum(bool(r.get('error')) for r in rows),
            terminal_stop_source=ep['terminal_stop_source'], final_distance_m=ep['metrics']['distance_to_goal'],
            collisions=sum(bool(r['metrics']['collisions']['is_collision']) for r in rows),
            origin=origin, batch_source=rel(result_path), steps_source=rel(steps_path), steps_sha256=sha(steps_path),
            http_s=distribution([r['http_s'] for r in case_requests]),
            timing_first=case_requests[0]['timing_index'], timing_end_exclusive=index,
            trajectory=t))
    assert index == raw['timing_end_exclusive'] and len(requests) == raw['actual_model_calls']
    stats = summarize_rows(cases, requests)
    for key in ('sr', 'spl', 'request_total_s'):
        close(stats[key], raw[key])
    close(stats['http_s']['p50'], raw['request_median_s'])
    close(stats['http_s']['p95'], raw['request_p95_s'])
    assert stats['success_count'] == raw['success_count'] and stats['error_count'] == raw['error_count']
    gpu_path = folder/'gpu_samples.csv'
    samples = [line.split(',') for line in gpu_path.read_text(encoding='utf-8').splitlines()]
    samples = [parts for parts in samples if len(parts) >= 3]
    memory = [float(parts[1]) for parts in samples]
    assert memory
    close(max(memory), raw['sampled_whole_card_peak_mib'])
    memory_window = dict(source=rel(gpu_path), sha256=sha(gpu_path), origin=origin,
        case_ids=list(identity), sample_count=len(memory), first_timestamp=samples[0][0].strip(),
        last_timestamp=samples[-1][0].strip(), target_interval_ms=200,
        peak_mib=max(memory), minimum_mib=min(memory), median_mib=statistics.median(memory),
        scope='整卡采样；当前evaluator生命周期含环境初始化和两次导航预热；不含服务启动、形状预热及尾部flush。')
    install = None
    if candidate:
        data = read(service/'w4a8_opt_install.json')
        assert data['actual_projection_count'] == 144 and not data['weight_requantization']
        assert data['original_weight_tensors_retained'] and data['checkpoint_sha256'] == launch['model_weights_sha256']
        assert data['selection_sha256'] == launch['selection_sha256']
        install = {k:data[k] for k in ('checkpoint_sha256','selection_sha256','kernel_sha256',
                   'dispatch_policy','weight_requantization','original_weight_tensors_retained','additional_weight_bytes')}
        install.update(source=rel(service/'w4a8_opt_install.json'), sha256=sha(service/'w4a8_opt_install.json'),
                       additional_resident_cache_mib=data['additional_weight_bytes']/1024**2)
    return dict(source=rel(result_path), source_sha256=sha(result_path), origin=origin,
        supporting_sources_sha256={rel(p):sha(p) for p in
            (service/'launch.json',service/'effective_inprocess_engine.json',service/'execution_audit.json',
             service/'startup_graph_capture.json',folder/'manifest.json',folder/'summary.json',folder/'warmups.json')},
        session=raw.get('session'), recipe=launch['recipe'], model_weights_sha256=launch['model_weights_sha256'],
        model_config_sha256=launch.get('model_config_sha256'), service_source_sha256=launch['sources_sha256'],
        effective_engine=effective['effective_engine_config'], requested_engine=launch['engine'],
        manifest_source=rel(folder/'manifest.json'), manifest_sha256=sha(folder/'manifest.json'),
        timing_first_actual=first_actual, timing_end_exclusive=index, summary=stats,
        memory_window=memory_window, install=install, cases=cases, requests=requests, trajectories=trajectories)


def aggregate_batches(batches, roster):
    """Generic raw-row aggregation used for both experiments, with no case overlap."""
    cases = [c for b in batches for c in b['cases']]
    requests = [r for b in batches for r in b['requests']]
    ids = [c['episode_id'] for c in cases]
    assert len(ids) == len(set(ids)) and set(ids).issubset(roster)
    order = {eid:i for i,eid in enumerate(roster)}
    cases.sort(key=lambda c:order[c['episode_id']])
    assert len({b['model_weights_sha256'] for b in batches}) == 1
    assert len({object_sha({k:b['effective_engine'][k] for k in ENGINE}) for b in batches}) == 1
    stats = summarize_rows(cases, requests)
    windows = [b['memory_window'] for b in batches]
    origin_stats = {}
    for origin in dict.fromkeys(b['origin'] for b in batches):
        cb = [c for c in cases if c['origin'] == origin]
        rb = [r for r in requests if r['origin'] == origin]
        origin_stats[origin] = summarize_rows(cb, rb)
        origin_stats[origin]['sampled_whole_card_peak_mib'] = max(w['peak_mib'] for w in windows if w['origin']==origin)
    stats.update(sampled_whole_card_peak_mib=max(w['peak_mib'] for w in windows),
        window_peak_range_mib=[min(w['peak_mib'] for w in windows), max(w['peak_mib'] for w in windows)],
        memory_windows=windows, by_origin=origin_stats, cases=cases, request_rows=requests,
        model_weights_sha256=batches[0]['model_weights_sha256'], recipe=batches[0]['recipe'],
        effective_common_engine={k:batches[0]['effective_engine'][k] for k in ENGINE},
        batches=[{k:v for k,v in b.items() if k not in ('cases','requests','trajectories')} for b in batches],
        missing_case_ids=[eid for eid in roster if eid not in ids],
        provenance_counts=dict(Counter(c['origin'] for c in cases)))
    return stats


def compare_groups(reference, candidate, algorithm, scope):
    a = {c['episode_id']:c for c in reference['cases']}
    b = {c['episode_id']:c for c in candidate['cases']}
    assert reference['model_weights_sha256'] == candidate['model_weights_sha256']
    common = [eid for eid in a if eid in b]
    fields = ('initial_input_sha256','action_sequence_sha256','model_outputs_sha256','complete_semantic_trajectory_sha256')
    checks = {eid:{f:a[eid]['trajectory'][f] == b[eid]['trajectory'][f] for f in fields} for eid in common}
    assert all(v['initial_input_sha256'] for v in checks.values())
    same_roster = set(a) == set(b)
    out = dict(algorithm=algorithm, scope=scope, same_roster=same_roster, compared_cases=len(common),
        trajectories=checks, equal_case_counts={f:sum(v[f] for v in checks.values()) for f in fields},
        differing_case_ids={f:[eid for eid,v in checks.items() if not v[f]] for f in fields})
    if same_roster:
        out.update(sr_delta_percentage_points=100*(candidate['sr']-reference['sr']),
            spl_delta=candidate['spl']-reference['spl'],
            http_p50_reduction_percent=100*(1-candidate['http_s']['p50']/reference['http_s']['p50']),
            http_p95_reduction_percent=100*(1-candidate['http_s']['p95']/reference['http_s']['p95']),
            peak_memory_delta_mib=candidate['sampled_whole_card_peak_mib']-reference['sampled_whole_card_peak_mib'])
    return out


def stage1(run, allow_partial=False):
    manifest = read(ROOT/'data/baseline/navigation_repair_20261112/original100.json')
    roster = list(map(str, manifest['episodes']))
    identity = dict(zip(roster,map(str,manifest['trajectory_ids'])))
    assert len(roster) == len(set(roster)) == 100
    groups, accepted = {}, []
    for number,label in enumerate(LABELS):
        old = OLD/f'{number:02d}_{label}'/'result.json'
        batches = [audit_batch(old, 'reused20')]
        for chunk in range(1,5):
            receipt_path = run/'stage1'/label/f'chunk{chunk:02d}'/'accepted.json'
            if not receipt_path.exists():
                continue
            receipt = read(receipt_path)
            result = project_path(receipt['result_relative_to_root'])
            assert result.is_relative_to(receipt_path.parent), 'Accepted result escapes owned chunk'
            assert sha(result) == receipt['sha256'], 'Accepted result changed'
            batch = audit_batch(result, 'new80')
            assert batch['session']['label'] == label and batch['summary']['case_count'] == 20
            assert batch['service_source_sha256'] == batches[0]['service_source_sha256']
            assert batch['model_weights_sha256'] == batches[0]['model_weights_sha256']
            if batch['install']:
                for key in ('checkpoint_sha256','selection_sha256','kernel_sha256','dispatch_policy','additional_weight_bytes'):
                    assert batch['install'][key] == batches[0]['install'][key], ('Candidate changed', key)
            batches.append(batch)
            accepted.append(dict(source=rel(receipt_path), sha256=sha(receipt_path), receipt=receipt))
        group = aggregate_batches(batches,roster)
        assert all(identity[c['episode_id']] == c['trajectory_id'] for c in group['cases'])
        group.update(label=label, algorithm=label.split('_')[0], arm='candidate' if label.endswith('candidate') else 'old_w4a8')
        if not allow_partial:
            assert group['case_count'] == 100 and not group['missing_case_ids'], (label, group['case_count'])
        groups[label] = group
    comparisons=[]
    for algorithm in ('awq','gptq'):
        a,b = groups[algorithm+'_old_w4a8'],groups[algorithm+'_candidate']
        comparisons.append(compare_groups(a,b,algorithm,'all_available_same100_members'))
        for origin in ('reused20','new80'):
            ca, cb = [c for c in a['cases'] if c['origin']==origin], [c for c in b['cases'] if c['origin']==origin]
            if not ca or not cb:
                continue
            aa = dict(a['by_origin'][origin],cases=ca,model_weights_sha256=a['model_weights_sha256'])
            bb = dict(b['by_origin'][origin],cases=cb,model_weights_sha256=b['model_weights_sha256'])
            comparisons.append(compare_groups(aa,bb,algorithm,origin))
    return dict(schema_version=1, status='complete' if all(g['case_count']==100 for g in groups.values()) else 'in_progress',
        generated_utc=datetime.now(timezone.utc).isoformat(), study='W4A8原内核与额外INT8执行缓存优化，同固定100开发案例',
        roster_source=rel(ROOT/'data/baseline/navigation_repair_20261112/original100.json'),
        roster_sha256=sha(ROOT/'data/baseline/navigation_repair_20261112/original100.json'),
        roster=roster, groups=groups, comparisons=comparisons, accepted_receipts=accepted,
        statistics=dict(http='合并逐案例原始model_called=true请求；排除两次形状预热、两次evaluator预热、flush和动作队列零秒。分位数采用线性插值，不平均各批分位数。',
            phases='逐真实请求CUDA事件区间；视觉编码、语言Prefill、模型Prefill分别统计，模型Prefill包含视觉/语言等工作，不相加各阶段中位数。',
            decode='Decode总模型CUDA区间 / 实际Decode前向次数；另报返回Token数，两者不混用。',
            memory='合并相同定义evaluator采样窗口的整卡峰值取最大；每批原始CSV、时间边界、样本数及峰值独立保留。不同日期桌面基线可有差异，缓存分配量不等于整卡峰值。'),
        limitations=['100条是既有开发案例，不是独立最终测试集；每组只运行一次，不据此给出泛化显著性。',
            '同20与新增80是不同案例子集，其差异仅用于观察扩展稳定性，不代表时间漂移的配对重复试验。',
            '原版指原W4A8内核加统一新系统；优化版精确展开W4值并重排为INT8执行缓存、优化Prefill分块，Decode沿用原W4A8，属于显存换速度，不是仅W4常驻。',
            '聚合真实导航请求工作量受轨迹影响；只有轨迹完全一致时可进一步解释同工作负载的请求差异，固定输入试验另列。'])


def markdown(report):
    lines=['# W4A8 原版／优化版同100案例扩展', '',
           '状态：'+('四组各100条完成。' if report['status']=='complete' else '进行中；下表仅为已验收数据，不能作为完整100条结论。'), '',
           '原版和优化版均使用新系统：inprocess、UniExecutor、prefill_interval=2、完整Prefill3072、session4096、batch/TP/DP=1、FP16 KV64×64、Decode CUDA Graph；不启用前缀缓存或Token压缩。以effective receipt核验实际进程内执行。', '',
           '| 配置 | 案例/成功 | SR | SPL | HTTP P50/P95（s） | P99/最大（s） | 整卡峰值（MiB） | 复用/新增 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,g in report['groups'].items():
        name=g['algorithm'].upper()+(' 优化W4A8' if g['arm']=='candidate' else ' 原W4A8')
        p=g['http_s']; counts=g['provenance_counts']
        lines.append(f"| {name} | {g['case_count']}/{g['success_count']} | {g['sr']:.1%} | {g['spl']:.4f} | {p['p50']:.3f}/{p['p95']:.3f} | {p['p99']:.3f}/{p['maximum']:.3f} | {g['sampled_whole_card_peak_mib']:.0f} | {counts.get('reused20',0)}/{counts.get('new80',0)} |")
    lines+=['','| 配置 | 视觉P50/P95 ms | 语言Prefill P50/P95 ms | 模型Prefill P50/P95 ms | Decode ms/实际前向 | 实际前向/返回Token |',
            '|---|---:|---:|---:|---:|---:|']
    for label,g in report['groups'].items():
        phase=lambda k:f"{g['phases'][k]['p50']:.2f}/{g['phases'][k]['p95']:.2f}"
        lines.append(f"| {label} | {phase('vision_ms')} | {phase('language_prefill_ms')} | {phase('model_prefill_ms')} | {g['decode_ms_per_actual_forward']:.3f} | {g['actual_decode_forwards']}/{g['completion_tokens']} |")
    lines+=['','| 权重与比较范围 | 可配对案例 | HTTP P50/P95降幅 | SR差（百分点） | SPL差 | 动作/输出/语义轨迹一致数 | 峰值增量MiB |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for c in report['comparisons']:
        n=c['equal_case_counts']; eq=f"{n['action_sequence_sha256']}/{n['model_outputs_sha256']}/{n['complete_semantic_trajectory_sha256']}"
        if c['same_roster']:
            lines.append(f"| {c['algorithm'].upper()} {c['scope']} | {c['compared_cases']} | {c['http_p50_reduction_percent']:.2f}%/{c['http_p95_reduction_percent']:.2f}% | {c['sr_delta_percentage_points']:+.1f} | {c['spl_delta']:+.4f} | {eq} | {c['peak_memory_delta_mib']:+.0f} |")
        else:
            lines.append(f"| {c['algorithm'].upper()} {c['scope']} | {c['compared_cases']} | 名单尚未齐，不比较汇总 | — | — | {eq} | — |")
    if report['status']=='complete':
        lines.append('')
        for algorithm in ('awq','gptq'):
            chosen={c['scope']:c for c in report['comparisons'] if c['algorithm']==algorithm}
            total,old=chosen['all_available_same100_members'],chosen['reused20']
            g0,g1=report['groups'][algorithm+'_old_w4a8'],report['groups'][algorithm+'_candidate']
            equal=total['equal_case_counts']['complete_semantic_trajectory_sha256']
            lines.append(f"{algorithm.upper()}扩至100条后，HTTP P50/P95降幅为{total['http_p50_reduction_percent']:.2f}%/{total['http_p95_reduction_percent']:.2f}%，"
                         f"原20条为{old['http_p50_reduction_percent']:.2f}%/{old['http_p95_reduction_percent']:.2f}%。"
                         f"逐案例复核有{equal}/100条完整语义轨迹相同；SR差{total['sr_delta_percentage_points']:+.1f}个百分点、SPL差{total['spl_delta']:+.4f}。"
                         f"P99由{g0['http_s']['p99']:.3f}s变为{g1['http_s']['p99']:.3f}s，最大请求由{g0['http_s']['maximum']:.3f}s变为{g1['http_s']['maximum']:.3f}s；所有长尾样本保留。"
                         f"整卡峰值由{g0['sampled_whole_card_peak_mib']:.0f}变为{g1['sampled_whole_card_peak_mib']:.0f}MiB。")
    lines+=['','同20和新增80分别统计如下，二者是不同案例子集，不能把质量变化解释为运行时间漂移。','',
            '| 配置/来源 | 案例/成功 | SR/SPL | HTTP P50/P95 s | 整卡峰值MiB |', '|---|---:|---:|---:|---:|']
    for label,g in report['groups'].items():
        for origin,stats in g['by_origin'].items():
            lines.append(f"| {label}/{origin} | {stats['case_count']}/{stats['success_count']} | {stats['sr']:.1%}/{stats['spl']:.4f} | {stats['http_s']['p50']:.3f}/{stats['http_s']['p95']:.3f} | {stats['sampled_whole_card_peak_mib']:.0f} |")
    lines+=['','优化版在启动时精确展开并重排原W4数值为INT8执行缓存，保持A8量化规则与原W4A8 Decode。']
    for label,g in report['groups'].items():
        if g['arm']=='candidate':
            values={b['install']['additional_resident_cache_mib'] for b in g['batches']}
            assert len(values)==1
            lines.append(f"{g['algorithm'].upper()}额外常驻执行缓存为{next(iter(values)):.0f} MiB；这不是整卡峰值，也不能称为仅W4常驻。")
    lines+=['','统计与边界：','']+[f'- {v}' for v in report['statistics'].values()]
    lines+=['','证据与限制：','']+[f'- {v}' for v in report['limitations']]
    for label,g in report['groups'].items():
        lines.append(f"- {label}：失败案例 {', '.join(g['failed_case_ids']) or '无'}；质量错误{g['error_count']}；各批峰值范围{g['window_peak_range_mib'][0]:.0f}–{g['window_peak_range_mib'][1]:.0f} MiB。")
    lines+=['','机器可读JSON保留逐案例证据、全部真实请求与阶段计时、每批原始结果及采样CSV哈希、accepted来源、每个案例的轨迹核对；历史报告未被修改。']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--output-prefix',type=Path,default=DEFAULT_REPORT)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    report=stage1(project_path(args.study_root),args.allow_partial)
    prefix=project_path(args.output_prefix)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    prefix.with_suffix('.json').write_text(text,encoding='utf-8')
    prefix.with_suffix('.md').write_text(markdown(report),encoding='utf-8')
    print(json.dumps(dict(status=report['status'],output=rel(prefix),
        cases={k:v['case_count'] for k,v in report['groups'].items()}),ensure_ascii=False))


if __name__=='__main__':
    main()
