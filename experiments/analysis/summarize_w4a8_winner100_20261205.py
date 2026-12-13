"""Reconstruct the slide-17 optimization comparison from closed-loop navigation evidence (CPU only)."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from navigation_precision_quality import verify_step
from summarize_navigation_quant_20261201 import (
    ENGINE, POLICY_FIELDS, ROOT, close, distribution, object_sha, read, rel, sha, trajectory,
)

RUN = ROOT / 'logs/navigation_w4a8_winner100_20261205'
BASELINE = ROOT / 'reports/navigation_w4a8_same100_20261201.json'
ROSTER = ROOT / 'data/baseline/navigation_repair_20261112/original100.json'
PILOT = ROOT / 'reports/navigation_w4a8_next_best_20261204.json'
BASELINE_AUDIT = ROOT / 'reports/navigation_w4a8_combined100_baseline_audit_20261205.json'
OUT = ROOT / 'reports/navigation_w4a8_winner100_20261205'
METHODS = ('awq', 'gptq')


def source(path):
    return {'path': rel(path), 'sha256': sha(path)}


def checked_result(path, expected_sha):
    assert path.is_relative_to(ROOT / 'logs') and sha(path) == expected_sha, path
    r = read(path)
    assert r['status'] == 'complete', path
    return r


def accepted_results(method):
    accepted = []
    for chunk in range(1, 6):
        receipt = RUN / method / f'chunk{chunk:02d}' / 'accepted.json'
        if not receipt.is_file():
            continue
        record = read(receipt)
        path = (ROOT / record['result_relative_to_root']).resolve()
        assert path.is_relative_to(receipt.parent.resolve()), receipt
        accepted.append((path, record, receipt))
    return accepted


def phase(service, index, step):
    path = service / f'timing_{index:03d}.json'
    data = read(path)
    assert data['index'] == index
    prefill, *decodes = data['steps']
    assert prefill['phase'] == 'prefill' and prefill['rows'] == step['usage']['prompt_tokens']
    assert decodes and all(d['phase'] == 'decode' and d['execution_mode'] == 'replay'
                           and d['rows'] == 1 for d in decodes)
    def timer(s, name):
        value = s['timers'][name]['cuda_interval_ms']
        assert math.isfinite(value) and value >= 0
        return value
    first_logits = timer(prefill, 'logits')
    return dict(timing_index=index, vision_ms=timer(prefill, 'vision'),
                language_prefill_ms=timer(prefill, 'language') + first_logits,
                model_prefill_ms=timer(prefill, 'model') + first_logits,
                decode_ms=sum(timer(d, 'model') + timer(d, 'logits') for d in decodes),
                decode_forwards=len(decodes))


def memory_window(folder, raw):
    path = folder / 'gpu_samples.csv'
    assert sha(path) == raw['gpu_samples_sha256']
    with path.open(encoding='utf-8', newline='') as f:
        samples = [r for r in csv.reader(f) if len(r) >= 3]
    values = [float(r[1]) for r in samples]
    assert values and all(math.isfinite(v) and v > 0 for v in values)
    close(max(values), raw['sampled_whole_card_peak_mib'])
    return dict(**source(path), samples=len(values), first=samples[0][0].strip(),
                last=samples[-1][0].strip(), peak_mib=max(values), min_mib=min(values),
                interval_ms=raw['memory_sampling_target_ms'], scope=raw['memory_scope'])


def batch(path, raw, method, arm, weights, roster):
    service = path.parent / 'service'
    folder = path.parent / 'navigation'
    session = raw['session']
    expected = ('serve_navigation_w4a8_opt_20261130.py' if arm == 'before'
                else 'serve_navigation_w4a8_silu_cpu_jpeg_20261204.py')
    assert Path(session['service_entry']).name == expected and session['algorithm'] == method
    launch = read(service / 'launch.json')
    assert raw['model_weights_sha256'] == launch['model_weights_sha256'] == weights
    effective = read(service / 'effective_inprocess_engine.json')
    config = effective['effective_engine_config']
    assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
    assert config['enable_mp_engine'] is False and all(config[k] == v for k, v in ENGINE.items())
    if arm == 'after':
        assert launch['decode_mode'] == 'groupmajor_dp4a_bn16' and launch['prefill_mode'] == 'fused_silu_a8'
        assert launch['vision_cache_contract'] and launch['jpeg_preprocess_contract']
    summary = read(folder / 'summary.json')
    manifest = read(folder / 'manifest.json')
    assert all(manifest[k] == roster[k] for k in POLICY_FIELDS)
    assert len(read(folder / 'warmups.json')) == 2 and raw['timing_start'] == 2
    expected_ids = dict(zip(map(str, roster['episodes']), map(str, roster['trajectory_ids'])))
    assert set(map(str, manifest['episodes'])) == {str(e['episode_id']) for e in raw['episodes']}
    # Habitat may group scenes when running the manifest. Timing indexes follow evaluator execution order.
    assert [str(e['episode_id']) for e in raw['episodes']] == [str(e['episode_id']) for e in summary['episodes']]
    assert list(map(str, manifest['trajectory_ids'])) == [expected_ids[str(i)] for i in manifest['episodes']]
    entries = {str(e['episode_id']): e for e in summary['episodes']}
    index = raw['timing_start'] + 2
    cases = {}
    assert len(entries) == summary['episode_count'] == raw['case_count']
    for result in raw['episodes']:
        eid = str(result['episode_id'])
        ep = entries[eid]
        assert eid not in cases and str(ep['trajectory_id']) == str(result['trajectory_id']) == expected_ids[eid]
        stepfile = folder / f'episode_{eid}' / 'steps.jsonl'
        steps_source = source(stepfile)
        assert steps_source['sha256'] == raw['step_files_sha256'][steps_source['path']]
        steps = [json.loads(line) for line in stepfile.read_bytes().splitlines()]
        requests = []
        for idx, step in enumerate(steps):
            assert step['step'] == idx
            verify_step(step)
            if not step['model_called']:
                continue
            request = phase(service, index, step)
            request.update(step=idx, http_s=step['model_request_s'], tokens=step['usage']['completion_tokens'],
                           input_sha256=object_sha([step['request_text'], step['request_image_sha256'],
                                                   step['image_count'], step['usage']['prompt_tokens']]),
                           output_sha256=object_sha(step['raw']),
                           usage_finish_sha256=object_sha([step['usage'], step['finish_reason']]))
            requests.append(request)
            index += 1
        assert len(steps) == result['steps'] == ep['steps'] and len(requests) == result['actual_model_calls']
        success = int(steps[-1]['action'] == 'STOP' and ep['terminal_stop_source'] == 'model'
                      and not steps[-1].get('error') and ep['metrics']['distance_to_goal'] < manifest['success_distance_m'])
        spl = success * ep['start_distance_m'] / max(ep['path_length_m'], ep['start_distance_m'])
        assert success == result['success']
        close(spl, result['spl'])
        traces = trajectory(steps)
        assert traces == raw['trajectory_evidence'][eid]
        cases[eid] = dict(episode_id=eid, trajectory_id=expected_ids[eid], success=success,
                          spl=spl, steps=len(steps), errors=sum(bool(s.get('error')) for s in steps),
                          stop_source=ep['terminal_stop_source'], final_distance_m=ep['metrics']['distance_to_goal'],
                          http_s=distribution([r['http_s'] for r in requests]),
                          steps_source=steps_source, batch=rel(path), requests=requests,
                          traces={k: v for k, v in traces.items() if k.endswith('_sha256')})
    assert index == raw['timing_end_exclusive'] and index - raw['timing_start'] - 2 == raw['actual_model_calls']
    stats = summarize(cases)
    close(stats['http_s']['p50'], raw['request_median_s'])
    close(stats['http_s']['p95'], raw['request_p95_s'])
    close(stats['sr'], raw['sr'])
    close(stats['spl'], raw['spl'])
    assert stats['errors'] == raw['error_count']
    meta = dict(result=source(path), manifest=source(folder/'manifest.json'), launch=source(service/'launch.json'),
                effective_engine=source(service/'effective_inprocess_engine.json'), weights_sha256=weights,
                recipe=launch['recipe'], case_ids=list(cases), memory=memory_window(folder, raw),
                timing_first=4, timing_end_exclusive=index)
    return cases, meta


def summarize(cases):
    rows = [r for c in cases.values() for r in c['requests']]
    forwards = sum(r['decode_forwards'] for r in rows)
    mean = lambda key: statistics.fmean(r[key] for r in rows)
    http = distribution([r['http_s'] for r in rows])
    successes = sum(c['success'] for c in cases.values())
    return dict(n=len(cases), successes=successes, sr=successes / len(cases),
                spl=statistics.fmean(c['spl'] for c in cases.values()), requests=len(rows),
                failed_case_ids=[k for k,c in cases.items() if not c['success']],
                errors=sum(c['errors'] for c in cases.values()), http_s=http,
                stages=dict(requests=len(rows), tokens=mean('tokens'), vision_ms=mean('vision_ms'),
                            language_prefill_ms=mean('language_prefill_ms'), model_prefill_ms=mean('model_prefill_ms'),
                            decode_forwards=forwards, forwards_per_request=forwards/len(rows),
                            decode_ms=mean('decode_ms'), decode_ms_per_forward=sum(r['decode_ms'] for r in rows)/forwards,
                            residual_ms=http['mean']*1000 - mean('vision_ms') - mean('language_prefill_ms') - mean('decode_ms'),
                            total_ms=http['mean'] * 1000))


def reduction(old, new):
    return 100 * (1 - new/old)


def compare(before, after):
    assert before.keys() == after.keys()
    a, b = summarize(before), summarize(after)
    pairs = {}
    strict_before, strict_after = [], []
    for eid in before:
        old, new = before[eid], after[eid]
        assert old['trajectory_id'] == new['trajectory_id']
        checks = {k: old['traces'][k] == new['traces'][k] for k in old['traces']}
        old_steps = {r['step']: r for r in old['requests']}
        exact = []
        for r in new['requests']:
            prev = old_steps.get(r['step'])
            if prev is not None and prev['input_sha256'] == r['input_sha256']:
                exact.append((prev,r))
        strict_before.extend(p['http_s'] for p,q in exact)
        strict_after.extend(q['http_s'] for p,q in exact)
        pairs[eid] = dict(trajectory_id=old['trajectory_id'], **checks, before_success=old['success'],
                          after_success=new['success'], before_spl=old['spl'], after_spl=new['spl'],
                          before_requests=len(old['requests']), after_requests=len(new['requests']),
                          matched_same_step_and_input=len(exact), same_output_among_matched=sum(
                              p['output_sha256']==q['output_sha256'] for p,q in exact),
                          same_usage_finish_among_matched=sum(p['usage_finish_sha256']==q['usage_finish_sha256'] for p,q in exact),
                          faster_on_matched_inputs=sum(q['http_s'] < p['http_s'] for p,q in exact),
                          p50_reduction_pct=reduction(old['http_s']['p50'], new['http_s']['p50']),
                          p95_reduction_pct=reduction(old['http_s']['p95'], new['http_s']['p95']))
    order = sorted(pairs, key=lambda eid: pairs[eid]['p50_reduction_pct'])
    exact_http = None
    if strict_before:
        u, v = distribution(strict_before), distribution(strict_after)
        exact_http = dict(before=u, after=v, p50_reduction_pct=reduction(u['p50'],v['p50']),
                          p95_reduction_pct=reduction(u['p95'],v['p95']))
    return dict(before=a, after=b, pairs=pairs, successes_lost=[k for k,v in pairs.items() if v['before_success']>v['after_success']],
                successes_gained=[k for k,v in pairs.items() if v['before_success']<v['after_success']],
                sr_delta_pp=(b['sr']-a['sr'])*100, spl_delta=b['spl']-a['spl'],
                http_reduction_pct={k:reduction(a['http_s'][k], b['http_s'][k]) for k in ('mean','p50','p95','p99','maximum')},
                matching_cases={k:sum(v[k] for v in pairs.values()) for k in next(iter(before.values()))['traces']},
                mismatch_case_ids={k:[eid for eid,v in pairs.items() if not v[k]] for k in next(iter(before.values()))['traces']},
                matched_requests=len(strict_before), strict_matched_http=exact_http,
                same_output_among_matched=sum(v['same_output_among_matched'] for v in pairs.values()),
                same_usage_finish_among_matched=sum(v['same_usage_finish_among_matched'] for v in pairs.values()),
                faster_on_matched_inputs=sum(v['faster_on_matched_inputs'] for v in pairs.values()),
                case_p50_reduction_pct=distribution([pairs[k]['p50_reduction_pct'] for k in order]),
                non_improving_case_ids=[k for k in order if pairs[k]['p50_reduction_pct']<=0], weakest_case_ids=order[:3])


def build(partial):
    roster, prior, pilot = read(ROSTER), read(BASELINE), read(PILOT)
    ids = list(map(str, roster['episodes']))
    assert len(ids) == len(set(ids)) == 100 and prior['roster_sha256'] == sha(ROSTER)
    outcome = dict(scope='原第17页四项优化；真实闭环导航，既有固定100开发案例', roster=source(ROSTER),
                   baseline_report=source(BASELINE), pilot_report=source(PILOT), methods={})
    audit = read(BASELINE_AUDIT)
    assert audit['status'] == 'verified' and audit['historical_summary']['sha256'] == outcome['baseline_report']['sha256']
    outcome['baseline_audit'] = source(BASELINE_AUDIT)
    for method in METHODS:
        historical = prior['groups'][method+'_candidate']
        weights = historical['model_weights_sha256']
        idx = accepted_results(method)
        if not partial and len(idx)!=5:
            raise SystemExit(f'{method}: {len(idx)}/5 accepted chunks; use --progress or --partial')
        if not idx:
            continue
        pilot_ids = list(map(str, pilot['methods'][method]['winner']['case_order']))
        assert len(pilot_ids) == 4 and set(pilot_ids).issubset(ids)
        data = {'before':{}, 'after':{}}
        batches = {'before':[], 'after':[]}
        for path, receipt, receipt_path in idx:
            raw = checked_result(path, receipt['sha256'])
            cases, meta = batch(path, raw, method, 'after', weights, roster)
            assert set(cases) == set(map(str,receipt['episode_ids'])) and not (cases.keys() & data['after'].keys())
            data['after'].update(cases)
            meta['accepted'] = source(receipt_path)
            batches['after'].append(meta)
        for prior_batch in historical['batches']:
            if not set(prior_batch['memory_window']['case_ids']) & data['after'].keys():
                continue
            path = ROOT / prior_batch['source']
            raw = checked_result(path, prior_batch['source_sha256'])
            cases, meta = batch(path, raw, method, 'before', weights, roster)
            assert set(cases) == set(prior_batch['memory_window']['case_ids'])
            assert not (cases.keys() & data['before'].keys())
            data['before'].update(cases)
            batches['before'].append(meta)
        selected = [i for i in ids if i in data['after']]
        assert set(selected) == set(data['after']) and (partial or selected == ids)
        def subset(chosen):
            return compare(*({i:data[arm][i] for i in chosen} for arm in ('before','after')))
        metrics = subset(selected)
        if len(selected) == 100:
            from navigation_w4a8_case_bootstrap_20261205 import paired_latency_ci
            metrics['case_bootstrap'] = paired_latency_ci(*(
                {eid:[r['http_s'] for r in data[arm][eid]['requests']] for eid in selected}
                for arm in ('before','after')))
        for arm in ('before','after'):
            windows = batches[arm]
            covered = {e for w in windows for e in w['case_ids']}
            metrics[arm]['peak_mib'] = max(w['memory']['peak_mib'] for w in windows) if covered==set(selected) else None
        subsets = {}
        for key, group_ids in [('pilot4',[i for i in selected if i in pilot_ids]),
                               ('other96',[i for i in selected if i not in pilot_ids])]:
            if group_ids:
                subsets[key] = {k:v for k,v in subset(group_ids).items() if k!='pairs'}
        if len(selected)==100:
            for k in ('mean','p50','p95','p99','maximum'):
                close(metrics['before']['http_s'][k], historical['http_s'][k])
            close(metrics['before']['peak_mib'], historical['sampled_whole_card_peak_mib'])
        outcome['methods'][method] = dict(all=metrics, subsets=subsets, batches=batches,
            pilot_independent={k:audit['groups'][method][k] for k in ('pilot_before','pilot_after')},
            cases={arm:{eid:data[arm][eid] for eid in selected} for arm in ('before','after')})
    outcome['status'] = 'complete' if len(outcome['methods'])==2 and all(
        x['all']['after']['n']==100 for x in outcome['methods'].values()) else 'partial'
    return outcome


def markdown(report):
    methods = report['methods']
    completed = report['status'] == 'complete'
    body = ['# W4A8 四项优化的百例闭环导航验证', '',
            'AWQ 与 GPTQ 分别比较各自的优化前后版本。基线已启用 W4 权重精确预展开的 INT8 执行缓存和 Prefill 分块。'
            '本轮组合新增单 Token Decode 专用内核与权重重排、SiLU 与 A8 量化融合、历史图像视觉特征复用、JPEG 解码与预处理复用。', '']
    body.append('两种权重均已完成既定的 100 条案例，每种权重的优化前结果来自已核验的历史记录，优化后全部重跑。'
                if completed else '**中间结果**。仅计入已验收批次，两种权重的案例数请分别查看下表。')
    body += ['', '## 正确率与单步延迟', '',
             '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
             '|---|---:|---:|---:|---:|---:|']
    for name,m in methods.items():
        for arm,label in [('before','优化前'),('after','优化后')]:
            s = m['all'][arm]
            peak = '—' if s['peak_mib'] is None else str(round(s['peak_mib']))
            body.append(f"| {name.upper()} W4A8 {label} | {s['sr']:.1%} | {s['spl']:.4f} | {s['http_s']['p50']:.3f} | {s['http_s']['p95']:.3f} | {peak} |")
    body += ['', '单步延迟取正式导航中真实模型请求的 HTTP 往返耗时。合并逐请求原始记录后进行线性插值，排除动作队列的零耗时步骤、形状检查、预热与尾请求。'
             '峰值显存取各评测器窗口约每 200 毫秒采样的整卡最大值，包含环境初始化及两次评测预热，排除模型服务启动、形状检查及尾请求。', '']
    for name,m in methods.items():
        c = m['all']
        a,b,delta = c['before'],c['after'],c['http_reduction_pct']
        body.append(f"**{name.upper()}** 优化前成功 {a['successes']}/{a['n']} 例，优化后成功 {b['successes']}/{b['n']} 例。"
                    f"SR 变化 {c['sr_delta_pp']:+.1f} 个百分点，SPL 变化 {c['spl_delta']:+.4f}。"
                    f"P50、P95、单步总时延均值分别下降 {delta['p50']:.2f}%、{delta['p95']:.2f}%、{delta['mean']:.2f}%。"
                    f"前后分别有 {a['requests']}、{b['requests']} 次真实模型请求，记录的质量错误分别为 {a['errors']}、{b['errors']}。")
        if 'case_bootstrap' in c:
            ci = c['case_bootstrap']
            l50,h50 = ci['p50']['ci95_pct']
            l95,h95 = ci['p95']['ci95_pct']
            body.append(f"按案例配对重采样，P50 降幅的 95% 区间为 [{l50:.2f}%, {h50:.2f}%]，P95 为 [{l95:.2f}%, {h95:.2f}%]。")
        counts = c['matching_cases']
        body.append(f"逐例核对有 {counts['model_outputs_sha256']}/{b['n']} 例的全部输出相同，"
                    f"{counts['action_sequence_sha256']}/{b['n']} 例的动作序列相同，"
                    f"{counts['complete_semantic_trajectory_sha256']}/{b['n']} 例的完整语义轨迹相同。"
                    f"精确匹配同一案例、步骤及输入的 {c['matched_requests']} 次请求中，"
                    f"{c['same_output_among_matched']} 次输出相同，{c['same_usage_finish_among_matched']} 次 Token 用量及结束原因相同。")
        if c['mismatch_case_ids']['complete_semantic_trajectory_sha256']:
            changed = '、'.join(c['mismatch_case_ids']['complete_semantic_trajectory_sha256'])
            body.append(f"轨迹有差异的案例为 {changed}。总体分位数包含真实闭环工作量变化。")
            if c['strict_matched_http']:
                strict=c['strict_matched_http']
                body.append(f"仅取同输入配对请求时，P50、P95 降幅分别为 {strict['p50_reduction_pct']:.2f}%、{strict['p95_reduction_pct']:.2f}%。")
        if c['successes_lost'] or c['successes_gained']:
            body.append('成功转失败的案例为 ' + ('、'.join(c['successes_lost']) or '无') +
                        '，失败转成功的案例为 ' + ('、'.join(c['successes_gained']) or '无') + '。')
        body.append('')
    body += ['## 原四例与另外九十六例', '',
             '| 权重 | 本轮子集 | 成功数（前→后） | SPL（前→后） | 完整语义轨迹相同 | 单步延迟 P50 降幅 | 单步延迟 P95 降幅 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name,m in methods.items():
        for group,c in m['subsets'].items():
            a,b = c['before'],c['after']
            label = '原四例' if group=='pilot4' else '其余案例'
            body.append(f"| {name.upper()} | {label}（{a['n']}） | {a['successes']}→{b['successes']} | "
                        f"{a['spl']:.4f}→{b['spl']:.4f} | {c['matching_cases']['complete_semantic_trajectory_sha256']}/{a['n']} | "
                        f"{c['http_reduction_pct']['p50']:.2f}% | {c['http_reduction_pct']['p95']:.2f}% |")
    body += ['', '四例为 558、1164、591、1724。本表使用百例验证中的同四例及其补集，按各自全部正式请求计算分位数。'
             '第 17 页使用 12 月 4 日单独运行的四例基线和当时的候选结果。', '']
    for name,m in methods.items():
        group=m['subsets'].get('pilot4')
        if group and group['before']['n']==4:
            old=group['before']['http_s']
            dec4=m['pilot_independent']['pilot_before']
            body.append(f"同版本基线在两个日期的实测差异可从这四例看到。{name.upper()} 的基线 P50 从百例记录中的 "
                        f"{old['p50']:.5f} 秒变为 12 月 4 日的 {dec4['elapsed_p50_s']:.5f} 秒，"
                        f"P95 从 {old['p95']:.5f} 秒变为 {dec4['elapsed_p95_s']:.5f} 秒。")
    body += ['', '## 长尾及案例差异', '',
             '| 配置 | 单步延迟 P99（秒）↓ | 单步延迟最大值（秒）↓ |',
             '|---|---:|---:|']
    for name,m in methods.items():
        for arm,label in [('before','优化前'),('after','优化后')]:
            q = m['all'][arm]['http_s']
            body.append(f"| {name.upper()} W4A8 {label} | {q['p99']:.3f} | {q['maximum']:.3f} |")
    body.append('')
    for name,m in methods.items():
        c = m['all']
        weak = '、'.join(f"{eid}（{c['pairs'][eid]['p50_reduction_pct']:.2f}%）" for eid in c['weakest_case_ids'])
        slower = '、'.join(c['non_improving_case_ids']) or '无'
        body.append(f"{name.upper()} 逐例等权的 P50 降幅中位数为 {c['case_p50_reduction_pct']['p50']:.2f}%。"
                    f"收益最小的三例为 {weak}。P50 未降低的案例为 {slower}。")
        body.append('')
    body += ['## 分阶段时延', '', '以下为每次正式模型请求的算术均值，时间单位为毫秒。', '',
             '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name,m in methods.items():
        for arm,label in [('before','优化前'),('after','优化后')]:
            s = m['all'][arm]['stages']
            body.append(f"| {name.upper()} W4A8 {label} | {s['tokens']:.4f} | {s['vision_ms']:.2f} | "
                        f"{s['language_prefill_ms']:.2f} | {s['forwards_per_request']:.4f} × {s['decode_ms_per_forward']:.4f} ≈ "
                        f"{s['decode_ms']:.2f} | {s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    body += ['', 'Prefill、Decode 均含各自的输出层 Logits。语言 Prefill 加入首个输出 Token 的 Logits，Decode 累计包含所有实际前向及相应 Logits。'
             'Decode 单次均时按实际前向次数加权。视觉编码覆盖本次视觉调用，包括组合方案中的特征传输、缺失图像计算和重组。'
             '未细分净差额等于实测单步总时延减去视觉编码、语言 Prefill、Decode 累计。', '']
    for name,m in methods.items():
        a,b = m['all']['before']['stages'],m['all']['after']['stages']
        body.append(f"{name.upper()} 模型 Prefill 整段均值从 {a['model_prefill_ms']:.2f} 毫秒变为 {b['model_prefill_ms']:.2f} 毫秒。")
    body += ['', '模型 Prefill 包含视觉、语言和首个输出 Token 的 Logits，和分项存在重叠。', '',
             '## 证据与适用范围', '',
             '两臂使用相同量化权重、进程内 UniExecutor、调度间隔 2、完整 Prefill 3072、session 4096、batch/TP/DP 为 1、KV 64 块 × 64 Token，以及 Decode CUDA Graph。'
             '导航采用原作者图像历史和动作解析，temperature 0.3、top_p 0.95、max_tokens 512、seed 7、400 步预算，自然 EOS。'
             '两臂均保留约 3465 MiB 的 INT8 执行缓存，视觉和 KV 为 FP16，关闭前缀缓存和 Token 压缩。', '',
             '优化前来自 11 月 30 日和 12 月 1 日的已验收窗口，优化后来自本轮新运行。跨日期采样可能包含桌面占用、系统负载或时钟的变化。'
             '本实验观察的是四项措施组合的端到端效果。100 条均属既有开发案例，失败和长尾请求都参与统计，每种配置的每条案例各测一次。案例配对区间反映案例构成变化。', '',
             '配套 JSON 保存每批显存 CSV 的采样窗口和哈希、每例 steps.jsonl 来源、每次真实请求的步骤及对应的 service/timing 索引，'
             '并保留全部失败编号、输出及动作哈希、语义轨迹对照和分阶段数值。']
    return '\n'.join(body)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--progress',action='store_true',help='List validated chunk receipts, no artifact writes')
    mode.add_argument('--partial',action='store_true',help='Write separate intermediate report files')
    args = parser.parse_args()
    if args.progress:
        print(json.dumps({m:[{'receipt':rel(r), 'cases':len(e['episode_ids'])}
                             for _,e,r in accepted_results(m)] for m in METHODS},ensure_ascii=False))
        return
    result=build(args.partial)
    if not result['methods']:
        raise SystemExit('No accepted candidate chunks yet.')
    assert args.partial or result['status']=='complete'
    base = OUT.with_name(OUT.name+'_partial') if args.partial else OUT
    # The tempfile is local to each report. Replace only after full serialization succeeds.
    for suffix,content in [('.json',json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'),
                           ('.md',markdown(result))]:
        path=base.with_suffix(suffix)
        temp=path.with_suffix(suffix+'.tmp')
        temp.write_text(content,encoding='utf-8')
        temp.replace(path)
    print(json.dumps({k:{'cases':v['all']['after']['n'], 'p50_p95_mean_reduction_pct':v['all']['http_reduction_pct']}
                      for k,v in result['methods'].items()},ensure_ascii=False))


if __name__=='__main__':
    main()
