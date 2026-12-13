"""CPU-only paired audit of the four registered FP16+DART 75% navigation cases."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from navigation_stage2_common import ROOT, write
from summarize_navigation_quant_20261201 import ENGINE, POLICY_FIELDS, distribution, read, rel, sha, trajectory
from summarize_w4a16_latency_20261205 import scan_case
from summarize_w4a8_winner100_20261205 import checked_result, close, compare, memory_window, source, summarize


RUN = ROOT/'logs/navigation_fp16_dart75_opt_20261207'
OUT = ROOT/'reports/navigation_fp16_dart75_opt_20261207'
SUBSET = ROOT/'data/baseline/navigation_repair_20261112/subset20.json'
ORIGINAL = ROOT/'data/baseline/navigation_repair_20261112/original100.json'
FP16_SHA = 'b72a10c2b89a78f43c3c8bb05c4495b7d76dee85ec79f7125d9d795302aaa54b'
MEMORY_SCOPE = 'Entire evaluator lifetime, including two evaluator warmups; service startup and tail flush excluded'
HEADER = '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |'
NAMES = {'baseline':'FP16+DART 75% 原版','vision':'图像复用（CPU 选择器）',
         'selector':'GPU 选择器（4+4）','combined':'图像复用＋GPU 选择器（4+4）',
         'combined_p2':'图像复用＋GPU 选择器（2+2）'}
VISUAL = {'vision','combined','combined_p2'}
GPU = {'selector','combined','combined_p2'}


def fixed_cases():
    subset, full = read(SUBSET), read(ORIGINAL)
    ids, tracks = subset['episodes'][:4], subset['trajectory_ids'][:4]
    lookup = dict(zip(full['episodes'], full['trajectory_ids'], strict=True))
    assert ids == ['558', '1164', '591', '1724'] and [lookup[e] for e in ids] == tracks
    assert all(subset[k] == full[k] for k in POLICY_FIELDS)
    return dict(subset, episodes=ids, trajectory_ids=tracks)


def check_score(case, obs, manifest):
    assert (case['trajectory_id'], case['steps'], case['stop_source']) == (
        str(obs['trajectory_id']), obs['steps'], obs['terminal_stop_source'])
    distance = obs['metrics']['distance_to_goal']
    success = int(case['terminal_action'] == 'STOP' and case['stop_source'] == 'model'
                  and not case['terminal_error'] and distance < manifest['success_distance_m'])
    assert success == case['success']
    close(success * obs['start_distance_m'] / max(obs['path_length_m'], obs['start_distance_m']), case['spl'])
    case.update(final_distance_m=distance, path_length_m=obs['path_length_m'],
                start_distance_m=obs['start_distance_m'], time_limit_reached=obs['time_limit_reached'])


def dart_evidence(service, requests, arm):
    """Link every timed navigation request to its Prefill selection and first graph Decode."""
    proof = {}
    for path in service.glob('prefill_*.json'):
        pre = read(path)
        if pre.get('event') != 'image_prefill' or pre['request_index'] not in requests:
            continue
        index = pre['request_index']
        assert index not in proof and pre['keep_ratio'] == .75 and pre['prune_before_layer_index'] == 2
        assert pre['complete_prefill'] and pre['actual_mode'] == 'dart'
        assert pre['kv_quant_policy'] == 0 and pre['cache_allocation_reduced'] is False
        assert pre['weight_dtype'] == 'float16' and pre['awq_execution'] is None
        old, new = pre['image_tokens_per_image'], pre['retained_image_tokens_per_image']
        assert len(old) == pre['image_count'] == len(new) and 2 <= len(old) <= 9
        assert all(a > 0 and b == math.ceil(a * .75) for a,b in zip(old,new,strict=True))
        removed = sum(old) - sum(new)
        assert (pre['original_image_tokens'], pre['retained_image_tokens'], pre['removed']) == (
            sum(old), sum(new), removed)
        lower, upper = pre['lower_layer_kv_length'], pre['upper_layer_kv_length']
        assert lower == pre['scheduler_length'] == pre['original_length'] == requests[index]['prompt_tokens']
        assert upper == pre['retained_length'] == lower - removed and removed > 0
        assert path.stem == 'prefill_' + pre['trace_id']
        dec_path = path.with_name('first_decode_' + pre['trace_id'] + '.json')
        dec = read(dec_path)
        assert dec['request_index'] == index and dec['trace_id'] == pre['trace_id']
        assert dec['original_positions_preserved'] and dec['removed'] == dec['persistent_removed_buffer'] == removed
        assert dec['lower_layer_kv_length'] == lower+1 and dec['upper_layer_kv_length'] == upper+1
        pos = pre.get('kept_original_positions')
        if pos is not None:
            assert len(pos) == upper and pos[-1] == lower-1 and all(a<b for a,b in zip(pos,pos[1:]))
            kept_sha = hashlib.sha256(json.dumps(pos).encode()).hexdigest()
        else:
            kept_sha = pre['kept_original_positions_sha256']
        sel = pre['selection']
        assert sel['requested_keep_ratio'] == .75 and sel['nonvisual_tokens_preserved'] == lower-sum(old)
        assert (sel.get('implementation')=='batched_cuda_fp32') == (arm in GPU)
        pivots = 2 if arm == 'combined_p2' else 4
        assert len(sel['text_pivot_indices']) == pivots
        # Rebuild the sequence hash, including *all* original non-image positions.
        positions = set(range(lower))
        for image,span,n in zip(sel['images'],pre['image_spans'],new,strict=True):
            start,end = span
            selected = image['kept_sequence_indices']
            assert image['span'] == span and len(image['visual_pivot_indices']) == pivots
            assert len(selected) == n and selected == sorted(set(selected))
            assert start <= selected[0] <= selected[-1] < end and end <= lower
            positions.difference_update(range(start,end))
            positions.update(selected)
        assert len(positions) == upper and lower-1 in positions
        assert hashlib.sha256(json.dumps(sorted(positions)).encode()).hexdigest() == kept_sha
        proof[index] = dict(prefill=source(path), first_decode=source(dec_path), visual_before=sum(old),
                            visual_after=sum(new), per_image_before=old, per_image_after=new,
                            upper_prefill_tokens=upper, selection_positions_sha256=kept_sha)
    assert proof.keys() == requests.keys(), 'Every timed request must have a DART receipt'
    for index, entry in proof.items():
        requests[index]['dart'] = entry
    before, after = (sum(e[k] for e in proof.values()) for k in ('visual_before','visual_after'))
    return dict(requests=len(proof), original_visual_tokens=before, retained_visual_tokens=after,
                per_image_keep_fraction=after/before, requested_ratio=.75, prune_before_layer_index=2,
                image_budgets=sorted({(a,b) for e in proof.values() for a,b in
                                    zip(e['per_image_before'], e['per_image_after'], strict=True)}))


def acceleration_checks(service, arm, cases):
    checks = {}
    if arm in GPU:
        matches = []
        for i in (0,1):
            p = service/f'dart_selector_reference_{i:04d}.json'
            data = read(p)
            assert data['index'] == i and data['matching_visual'] >= .99*data['retained_visual']
            assert data['text_pivots'] == data['visual_pivots'] == (2 if arm=='combined_p2' else 4)
            matches.append(dict(evidence=source(p), **data))
        checks['gpu_selector_warmup_reference'] = matches
    if arm in VISUAL:
        numeric = []
        for i in (0,1):
            p = service/f'vision_cache_numeric_{i:04d}.json'
            o = read(p)
            assert o['passed'] and o['strict_bitwise_candidate']
            assert read(service/f'jpeg_preprocess_{i:04d}.json')['independent_native_bitwise_check']
            numeric.append(source(p))
        gate = read(service/'fast_pixel_gate.json')
        assert gate['exact'] and gate['natural_native_comparisons']==11
        totals = dict(image_slots=0, encoded_slots=0, decoded_jpeg_hits=0, prepared_hits=0, packed_images=0)
        resets = {}
        epochs = set()
        for eid,case in cases.items():
            first = case['requests'][0]['timing_index']
            p = service/f'vision_cache_reset_{first:04d}.json'
            reset = read(p)
            assert reset['after']==dict(entries=0,bytes=0) and reset['epoch'] not in epochs
            epochs.add(reset['epoch'])
            resets[eid] = source(p)
            for r in case['requests']:
                i = r['timing_index']
                v = read(service/f'vision_cache_request_{i:04d}.json')
                j = read(service/f'jpeg_preprocess_{i:04d}.json')
                pix = read(service/f'fast_pixel_request_{i:04d}.json')
                assert v['request_index'] == j['index'] == pix['index'] == i
                assert v['epoch'] == reset['epoch'] == json.dumps(j['epoch'],ensure_ascii=False,separators=(',',':'))
                assert v['completed_host_model_forward'] and pix['gates_seen']==11
                assert j['slots']==v['image_slots'] and not j['independent_native_bitwise_check']
                totals['image_slots'] += v['image_slots']
                totals['encoded_slots'] += v['native_encoded_image_slots']
                totals['decoded_jpeg_hits'] += j['decoded_hits']
                totals['prepared_hits'] += j['prepared_hits']
                totals['packed_images'] += pix['packed_images']
        checks['visual'] = dict(strict_feature_gates=numeric, input_packing_gate=source(service/'fast_pixel_gate.json'),
                                case_resets=resets, totals=totals)
    return checks


def window(arm, roster):
    acceptance = RUN/'pilot4'/arm/'accepted.json'
    rec = read(acceptance)
    path = (ROOT/rec['source']).resolve()
    assert path.is_relative_to(acceptance.parent) and rec['protocol'] == sha(RUN/'protocol.json')
    arm_protocol=acceptance.parent/'arm_protocol.json'
    assert rec['arm_protocol_sha256']==sha(arm_protocol)
    registered=read(arm_protocol)
    assert registered['arm']==arm and registered['protocol_sha256']==rec['protocol']
    raw = checked_result(path, rec['sha256'])
    service, nav = path.parent/'service', path.parent/'navigation'
    launch = read(service/'launch.json')
    effective = read(service/'effective_inprocess_engine.json')
    cfg = effective['effective_engine_config']
    assert launch['model_weights_sha256'] == FP16_SHA and effective['native_engine_observed']
    assert launch['recipe']['weight_bits']==launch['recipe']['activation_bits']==16
    assert launch['variant']==raw['arm']==arm and launch['graph']=='on' and launch['token']=='dart' and launch['keep_ratio']==.75
    assert registered['sources']==launch['sources_sha256']==raw['source_sha256']
    for name,wanted in registered['sources'].items():
        assert sha(service/'source_snapshot'/name)==wanted
    assert effective['executor_class'].endswith('UniExecutor') and cfg['enable_mp_engine'] is False
    assert all(cfg[k] == v for k,v in ENGINE.items())
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    actual = read(nav/'manifest.json')
    assert all(actual[k] == roster[k] for k in (*POLICY_FIELDS, 'episodes', 'trajectory_ids'))
    assert sha(nav/'manifest.json') == raw['manifest_sha256'] and raw['case_count'] == 4
    assert len(read(nav/'warmups.json')) == 2 and raw['timing_navigation_first_actual_request'] == 4
    assert raw['timing_start'] == 2 and not raw['infrastructure_errors'] and not raw['warmup_errors']
    locations = iter((service/f'timing_{i:03d}.json', i, None) for i in range(4, raw['timing_end_exclusive']))
    cases = {}
    for ep, obs in zip(raw['episodes'], read(nav/'summary.json')['episodes'], strict=True):
        eid = ep['episode_id']
        assert eid == str(obs['episode_id']) and eid not in cases
        steps = nav/f'episode_{eid}/steps.jsonl'
        case = scan_case(ep, steps, locations, raw['trajectory_evidence'][eid], raw['step_files_sha256'][rel(steps)])
        check_score(case, obs, actual)
        cases[eid] = case
    assert next(locations, None) is None and list(cases) == roster['episodes']
    assert [c['trajectory_id'] for c in cases.values()] == roster['trajectory_ids']
    m = summarize(cases)
    assert m['requests'] == raw['actual_model_calls'] and m['successes'] == raw['success_count']
    assert m['errors'] == raw['error_count']
    close(m['spl'], raw['spl'])
    close(m['http_s']['p50'], raw['request_median_s'])
    close(m['http_s']['p95'], raw['request_p95_s'])
    requests = {r['timing_index']:r for c in cases.values() for r in c['requests']}
    assert len(requests) == m['requests']
    dart=dart_evidence(service, requests, arm)
    route_path=path.with_name('dart_route_audit.json')
    assert raw['dart_route_evidence']==source(route_path)
    route=read(route_path)
    assert route['verified'] and route['verified_requests']==len(route['requests'])==len(requests)
    for idx,rr in enumerate(route['requests'],4):
        assert rr['index']==idx and rr['episode'] in cases and rr['step']==requests[idx]['step']
        ev=requests[idx]['dart']
        assert (rr['prefill'],rr['first_decode'],rr['positions_sha256'])==(ev['prefill'],ev['first_decode'],ev['selection_positions_sha256'])
    return dict(cases=cases, metrics=m, dart=dart, routes=source(route_path), arm_protocol=source(arm_protocol),
                acceleration=acceleration_checks(service,arm,cases), acceptance=source(acceptance),
                result=source(path), launch=source(service/'launch.json'),
                effective=source(service/'effective_inprocess_engine.json'), engine=cfg,
                weights_sha256=launch['model_weights_sha256'], sources_sha256=launch['sources_sha256'],
                memory=memory_window(nav,dict(raw, memory_scope=MEMORY_SCOPE, memory_sampling_target_ms=200)))


def matched_selections(before, after):
    matched = same = 0
    for eid, case in after.items():
        base = {(r['step'],r['input_sha256']): r for r in before[eid]['requests']}
        for r in case['requests']:
            old = base.get((r['step'],r['input_sha256']))
            if old is not None:
                matched += 1
                same += old['dart']['selection_positions_sha256'] == r['dart']['selection_positions_sha256']
    return dict(matched_inputs=matched, identical_selection_positions=same)


def historical_context(roster, baseline):
    report = ROOT/'reports/navigation_stage2_same100_20261109.json'
    old = read(report)
    path, expected = next((ROOT/k,h) for k,h in old['sources_sha256'].items() if k.endswith('/dart75_100.json'))
    assert sha(path)==expected
    group = read(path)
    assert old['metrics']['dart75'] == group and group['status']=='complete'
    cases = {str(e['episode_id']):e for e in group['episodes']}
    assert list(cases)==read(ORIGINAL)['episodes']
    sampled = [cases[e] for e in roster['episodes']]
    assert [str(e['trajectory_id']) for e in sampled]==roster['trajectory_ids']
    before=[]
    checks={}
    for e in sampled:
        eid=str(e['episode_id'])
        p,expected=next((ROOT/k,h) for k,h in group['step_files_sha256'].items() if Path(k).parent.name=='episode_'+eid)
        assert sha(p)==expected
        rows=list(map(json.loads,p.read_bytes().splitlines()))
        reports=trajectory(rows)
        requests=[step['model_request_s'] for step in rows if step['model_called']]
        assert len(requests)==e['actual_model_calls']
        before.extend(requests)
        checks[eid]=dict(steps=source(p),matches={k:reports[k]==v for k,v in baseline[eid]['traces'].items()})
    return dict(report=source(report), extract=source(path),
                cases=group['case_count'], successes=group['success_count'], spl=group['spl'],
                p50=group['request_median_s'], p95=group['request_p95_s'], peak_mib=group['sampled_whole_card_peak_mib'],
                source_notes=group['limitations'], original_four=sampled, used_as_latency_baseline=False,
                matched_four_old_system_http_s=distribution(before), four_comparisons_to_current_baseline=checks)


def build(arms):
    roster = fixed_cases()
    results = {}
    for arm in arms:
        print('Auditing',arm,flush=True)
        results[arm] = window(arm, roster)
    base = results['baseline']
    eligible = [a for a,g in results.items() if g['metrics']['successes'] >= base['metrics']['successes']
                and g['metrics']['errors'] <= base['metrics']['errors']]
    winner = min(eligible, key=lambda a: (results[a]['metrics']['http_s']['p50'], results[a]['metrics']['http_s']['p95']))
    comparisons = {}
    for a,g in results.items():
        cmp = compare(base['cases'], g['cases'])
        cmp.update(matched_selections(base['cases'], g['cases']))
        assert cmp['matched_inputs'] == cmp['matched_requests']
        comparisons[a] = cmp
    selection=read(RUN/'selection.json')
    assert selection['protocol_sha256']==sha(RUN/'protocol.json') and selection['winner']==winner
    for a,g in results.items():
        expected = selection['pilot'][a]
        assert expected['eligible']==(a in eligible)
        close(expected['p50'], g['metrics']['http_s']['p50'])
        close(expected['p95'], g['metrics']['http_s']['p95'])
    refs=sorted((RUN/'fixed_graph_reference').glob('attempt*/result.json'))
    assert refs
    reference=read(refs[-1])
    assert reference['passed'] and reference['matched_cells']==4 and reference['graph']==reference['eager']
    return dict(status='complete', episode_ids=roster['episodes'], trajectory_ids=roster['trajectory_ids'],
                fixed_four_source=source(SUBSET), original100_source=source(ORIGINAL),
                protocol=source(RUN/'protocol.json'), selection=source(RUN/'selection.json'),
                eligible=eligible, winner=winner, arms=results, comparisons=comparisons,
                original100_historical_context=historical_context(roster,base['cases']), graph_eager_reference=source(refs[-1]),
                summarizer=source(Path(__file__)))


def markdown(d, names):
    best = d['winner']
    eligible = d['eligible']
    cmp = d['comparisons'][best]
    before, after = cmp['before'], cmp['after']
    labels = {a: names.get(a,a) for a in d['arms']}
    lines = ['# FP16 + DART 保留 75% 四例优化实验','',
             f"固定开发案例为 {', '.join(d['episode_ids'])}。每个配置在相同权重、导航策略和通用系统下各跑一次四例。"
             '以同期原版的成功数为下限、请求或格式错误数为上限，按单步延迟 P50 排序，P50 相同时比较 P95。','',
             f"在 {len(eligible)} 个达标配置中，{labels[best]} 的 P50 最低。成功数由 {before['successes']}/4 到 "
             f"{after['successes']}/4，P50、P95 和均值分别降低 {cmp['http_reduction_pct']['p50']:.2f}%、"
             f"{cmp['http_reduction_pct']['p95']:.2f}% 和 {cmp['http_reduction_pct']['mean']:.2f}%。",'',HEADER,
             '|---|---:|---:|---:|---:|---:|']
    for arm,g in d['arms'].items():
        m = g['metrics']
        lines.append(f"| {labels[arm]} | {m['sr']:.0%} | {m['spl']:.4f} | {m['http_s']['p50']:.3f} | "
                     f"{m['http_s']['p95']:.3f} | {g['memory']['peak_mib']:.0f} |")
    second=d['comparisons']['combined_p2']
    base_times=before['http_s']
    winner_times=after['http_s']
    second_times=second['after']['http_s']
    gained='、'.join(second['successes_gained']) or '无'
    lines += ['',f"2+2 组成功 {second['after']['successes']}/4，相对原版新增成功案例为 {gained}。"
              f"其 P50 比本轮最低 P50 高 {(second_times['p50']-winner_times['p50'])*1000:.1f} 毫秒，"
              f"单步总时延均值为 {second_times['mean']*1000:.2f} 毫秒。"
              f"原版、4+4 组合与 2+2 组合的最慢请求分别为 {base_times['maximum']:.3f}、"
              f"{d['comparisons']['combined']['after']['http_s']['maximum']:.3f}、{second_times['maximum']:.3f} 秒。"]
    lines += ['','单步延迟合并四例全部真实导航模型请求，按 HTTP 往返时间计算分位数。预热、收尾和执行动作队列的零秒步骤均排除。峰值显存为评测器存活期间每 200 毫秒整卡采样的最大值，含评测器的两次预热。','',
              '原版使用 CPU 以 FP32 分别对各图执行 DART 选择，每图取四个视觉枢轴，所有图共享四个文本枢轴（4+4）。GPU 选择器把等长度图像成批处理，保留确定性排序和逐图预算；2+2 候选同时把两类枢轴数各减至两个。图像复用候选在案例内缓存历史图像特征和 JPEG、预处理结果。全部配置保留 FP16 权重、激活、视觉和 KV，输入的图像历史及顺序相同。','',
              '## 阶段时延','',
              '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for a,g in d['arms'].items():
        s = g['metrics']['stages']
        lines.append(f"| {labels[a]} | {s['tokens']:.4f} | {s['vision_ms']:.2f} | {s['language_prefill_ms']:.2f} | "
                     f"{s['forwards_per_request']:.4f} × {s['decode_ms_per_forward']:.4f} ≈ {s['decode_ms']:.2f} | "
                     f"{s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    lines += ['','表中时延单位为毫秒，按真实请求取均值。Prefill、Decode 均含各自的输出层 Logits。语言 Prefill 包含预测首个输出 Token 的 Logits，Decode 按实际前向次数累计。未细分净差额取单步总时延减视觉、语言 Prefill 和 Decode 累计。','',
              '| 配置 | 成功数／案例数 | 有效请求数 | 模型 Prefill（毫秒） | 实际 Decode 前向总数 | 请求或格式错误数 |',
              '|---|---:|---:|---:|---:|---:|']
    for a,g in d['arms'].items():
        m = g['metrics']
        lines.append(f"| {labels[a]} | {m['successes']}/4 | {m['requests']} | {m['stages']['model_prefill_ms']:.2f} | "
                     f"{m['stages']['decode_forwards']} | {m['errors']} |")
    lines += ['','模型 Prefill 整段包含视觉、语言及预测首个 Token 的输出层，语言 Prefill 是其子项。','',
              '## 配对核验','',
              '| 配置 | 同案例同输入请求数 | 保留位置一致的请求数 | 逐步输出相同的案例数 | 动作相同的案例数 | 完整轨迹相同的案例数 |',
              '|---|---:|---:|---:|---:|---:|']
    for a,c in d['comparisons'].items():
        t = c['matching_cases']
        lines.append(f"| {labels[a]} | {c['matched_requests']} | {c['identical_selection_positions']} | {t['model_outputs_sha256']}/4 | "
                     f"{t['action_sequence_sha256']}/4 | {t['complete_semantic_trajectory_sha256']}/4 |")
    def delta(ref, test):
        a=d['arms'][ref]['metrics']['http_s']['p50']
        b=d['arms'][test]['metrics']['http_s']['p50']
        return 100*(a-b)/a
    lines += ['',f"相对同期原版，单独开启图像复用的 P50 降幅为 {delta('baseline','vision'):.2f}%，"
                 f"单独把 4+4 DART 选择器移至 GPU 的降幅为 {delta('baseline','selector'):.2f}%。"
                 f"在同样图像复用和 GPU 执行的两组中，枢轴由 4+4 调为 2+2 的 P50 降幅为 {delta('combined','combined_p2'):.2f}%。负值表示时延上升。"]
    same=cmp['strict_matched_http']
    if same:
        lines += ['',f"仅取基线与胜出方案在同一案例、同一步骤且模型输入相同的 {cmp['matched_inputs']} 对请求，"
                     f"P50 降幅为 {same['p50_reduction_pct']:.2f}%，P95 降幅为 {same['p95_reduction_pct']:.2f}%。"
                     f"其中 {cmp['identical_selection_positions']} 对保留位置完全相同，"
                     f"{cmp['same_output_among_matched']} 对输出文本相同。"]
    budgets = d['arms'][best]['dart']['image_budgets']
    h = d['original100_historical_context']
    old4=h['matched_four_old_system_http_s']
    matching=sum(row['matches']['action_sequence_sha256'] for row in h['four_comparisons_to_current_baseline'].values())
    lines += ['',f"剪枝位于零编号第 2 层入口，前两层使用完整序列。从逐请求回执核验每张图像原始与保留视觉 Token 数"
                 f"（{'、'.join(f'{a}→{b}' for a,b in budgets)}），其余位置均保留。高层 Decode 的有效 KV 长度逐请求减少，固定 KV 池维持 64 块。",
              '',f"11 月旧系统的 FP16+DART 75% 百例记录为 {h['successes']}/{h['cases']} 成功，SPL {h['spl']:.4f}，单步延迟 "
                 f"P50/P95 为 {h['p50']:.3f}/{h['p95']:.3f} 秒，峰值显存 {h['peak_mib']:.0f} MiB。旧记录采用 eager Decode。此处的降幅以新系统同期四例原版为基准，两图／九图 × 18／64 个输出 Token 的固定输入核验记录了原版 Graph 与 eager 的真实输出和保留位置。",
              '',f"旧记录中相同四例的 P50/P95 为 {old4['p50']:.3f}/{old4['p95']:.3f} 秒。新系统四例原版为 "
                 f"{before['http_s']['p50']:.3f}/{before['http_s']['p95']:.3f} 秒。两个原版有 {matching}/4 例的完整动作序列一致。",
              '', '各案例的成功、SPL、终点距离、步骤、保留位置摘要、显存窗口、逐请求时延与来源哈希见同名 JSON。一次四例筛选支持在这些已测配置中选优，百例效果需要另行验证。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-arm', choices=tuple(NAMES), help='Audit one accepted arm without creating a final report')
    args=p.parse_args()
    if args.check_arm:
        one=window(args.check_arm, fixed_cases())
        print(json.dumps(dict(metrics=one['metrics'],dart=one['dart']),ensure_ascii=False))
    else:
        registered=read(RUN/'selection.json')['pilot']
        assert set(registered)==set(NAMES)
        data=build(NAMES)
        write(OUT.with_suffix('.json'),data,exclusive=False)
        md=OUT.with_suffix('.md')
        tmp=md.with_suffix('.md.tmp')
        tmp.write_text(markdown(data,NAMES),encoding='utf-8')
        tmp.replace(md)
        print('COMPLETE',rel(md),flush=True)
