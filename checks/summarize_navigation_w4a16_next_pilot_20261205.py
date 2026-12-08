"""Compare explicitly selected four-case W4A16 trials against the contemporaneous baseline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import summarize_w4a16_latency_20261205 as prior


LABEL={**prior.LABEL,
    'cache_fast':'图像缓存＋快速预处理',
    'cache_wide_fast':'扩容图像缓存＋快速预处理',
    'visual_miss':'GPU 视觉缓存＋仅上传缺失图像',
    'visual_miss_fast':'GPU 视觉缓存＋仅上传缺失图像＋快速预处理',
    'visual_miss_wide_fast':'GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存',
    'lt':'长 Prefill cuBLASLt',
    'lt_cache_fast':'长 Prefill cuBLASLt＋图像缓存＋快速预处理',
    'host_shared_64':'64 槽缓存＋快速预处理＋主机张量共享',
    'host_shared':'200 槽缓存＋快速预处理＋主机张量共享',
    'marlin':'单 Token Marlin Decode',
    'marlin_cache_fast':'单 Token Marlin Decode＋图像缓存＋快速预处理',
    'marlin_visual_miss_wide_fast':'单 Token Marlin Decode＋GPU 视觉缓存＋仅上传缺失图像＋扩容预处理缓存',
    'combo23':'单 Token Marlin Decode＋23 层长 Prefill 优化',
    'combo23_visual_miss_wide_fast':'单 Token Marlin Decode＋23 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传',
    'combo12_visual_miss_wide_fast':'单 Token Marlin Decode＋12 层长 Prefill 优化＋GPU 视觉缓存与缺失图像上传',
    'combo0compact_visual_miss_wide_fast':'单 Token Marlin Decode＋原 W4 门控连续写出＋GPU 视觉缓存与缺失图像上传',
    'fused36':'36 层长 Prefill 门控融合',
    'fused36_visual_miss_wide_fast':'36 层长 Prefill 门控融合＋GPU 视觉缓存与缺失图像上传',
}
OUT=prior.ROOT/'reports/navigation_w4a16_next_pilot_20261205'
STRONG_VISUAL='visual_miss_wide_fast'
MARLIN_VISUAL='marlin_visual_miss_wide_fast'
FUSED_VISUAL='fused36_visual_miss_wide_fast'
COMBO_VISUAL='combo23_visual_miss_wide_fast'
COMBO12_VISUAL='combo12_visual_miss_wide_fast'
COMPACT_VISUAL='combo0compact_visual_miss_wide_fast'
MATCHED_ARMS=[
    (STRONG_VISUAL,FUSED_VISUAL,'保留原 Decode，加入 36 层长 Prefill 门控融合'),
    ('marlin',MARLIN_VISUAL,'在纯 Marlin 上加入同一套视觉及输入处理优化'),
    (STRONG_VISUAL,MARLIN_VISUAL,'在相同视觉与输入处理配置下改用 Marlin Decode'),
    ('marlin',COMBO_VISUAL,'在纯 Marlin 上同时加入视觉处理和分层 Prefill 优化'),
    (MARLIN_VISUAL,COMBO_VISUAL,'保持 Marlin 及视觉配置，仅加入分层长 Prefill 优化'),
    (MARLIN_VISUAL,COMBO12_VISUAL,'保持 Marlin 及视觉配置，加入 12 层融合与其余层连续写出'),
    (COMBO12_VISUAL,COMBO_VISUAL,'保持 Marlin 及视觉配置，从 12 层融合扩展到 23 层'),
    (MARLIN_VISUAL,COMPACT_VISUAL,'保留原 W4 门控及 Marlin，仅将 36 层原生 SiLU 结果连续写出'),
    (COMPACT_VISUAL,COMBO12_VISUAL,'保持 Marlin、视觉及连续写出，加入 12 层门控融合'),
    (COMPACT_VISUAL,COMBO_VISUAL,'保持 Marlin、视觉及连续写出，加入 23 层门控融合'),
]
SCREENS=[
    ('压缩 W4、展开权重与 Decode 布局筛选','reports/navigation_w4a16_latency_kernel_screen_20261205.md',
     '比较原 W4 分块、展开 FP16、中心化 INT8 和两种 Decode 权重布局。报告区分冷缓存算子与整条导航路径。'),
    ('长 Prefill 直接读取 K/V','logs/navigation_w4a16_latency_20261205/direct_attention_micro_v2/result.json',
     '2810 和 2815 行时，与原注意力输出逐位相等的实现分别从 1.189 增至 1.214 毫秒、从 1.231 增至 1.269 毫秒。较快的 FlashAttention 实现存在浮点差异。'),
    ('长 Prefill 门控与下投影头对头','logs/navigation_w4a16_latency_20261205/gate_headtohead_v1/result.json',
     '在相同真实权重、输入长度及下投影计时窗口比较原 W4、cuBLASLt 与门控融合。导航表中只列实际运行过的完整配置。'),
    ('主机共享已预处理张量','logs/navigation_w4a16_latency_20261205/host_shared_cpu_v3/cpu_probe.json',
     'CPU 九图交接的中位耗时从 2.79 降至 0.27 毫秒，核对下游输入内容并验证修改检测与案例清空。此记录衡量主机交接耗时。'),
]


def supplement(window,variant,source_cases):
    record=prior.read(prior.ROOT/window['receipt']['path'])
    raw_path=prior.ROOT/record['result_relative_to_root']
    service=raw_path.parent/'service'
    launch=prior.read(service/'launch.json')
    for name,expected_sha in launch.get('extra_sources_sha256',{}).items():
        copy=(service/'source_snapshot'/name).resolve()
        assert copy.is_relative_to(service/'source_snapshot') and prior.sha(copy)==expected_sha
        if name.endswith('_gate_selection_v1.json'):
            choice=prior.read(copy)
            for relative,origin_sha in choice['sources_sha256'].items():
                origin=(prior.ROOT/relative).resolve()
                assert origin.is_relative_to(prior.ROOT) and prior.sha(origin)==origin_sha
    window['extra_sources_sha256']=launch.get('extra_sources_sha256',{})
    paths={}
    for relative,expected in record.get('supplemental_audits',{}).items():
        path=(prior.ROOT/relative).resolve()
        assert path.parent==raw_path.parent and path.name not in paths and prior.sha(path)==expected
        paths[path.name]=path
    expected=set()
    if variant not in ('baseline','cache','kernel','combined'):
        if variant in ('lt','lt_cache_fast'):
            expected.add('cublaslt_audit.json')
        if variant.startswith('marlin'):
            expected.add('marlin_audit.json')
        if variant.startswith('combo23'):
            expected.add('combo23_audit.json')
        if variant.startswith('combo12'):
            expected.add('combo12_audit.json')
        if variant.startswith('combo0compact'):
            expected.add('combo0compact_audit.json')
        if variant.startswith('fused36'):
            expected.add('fused36_audit.json')
        if variant not in ('lt','marlin','combo23','fused36'):
            expected.add('cache_audit.json')
        if 'visual_miss' in variant:
            expected.add('visual_miss_audit.json')
        if variant.endswith('fast') or variant.startswith('host_shared'):
            expected.add('fast_pixels_audit.json')
        if variant.startswith('host_shared'):
            expected.add('host_shared_audit.json')
    assert set(paths)==expected,(variant,paths.keys(),expected)
    window['supplemental_audits']={k:prior.source(p) for k,p in paths.items()}
    counts=sum(len(c['requests']) for c in source_cases.values())
    def verify_receipts(rows):
        for item in rows:
            p=(prior.ROOT/(item.get('source') or item['path'])).resolve()
            assert p.is_relative_to(raw_path.parent) and prior.sha(p)==item['sha256']
    if 'cache_audit.json' in paths:
        audit=prior.read(paths['cache_audit.json'])
        assert audit['numerical_gate_passed'] and audit['strict_bitwise_feature_gate']
        assert len(audit['case_cache_reset_receipts'])==4
        window['cache_counts']=prior.cache_counts(audit,(r for c in source_cases.values() for r in c['requests']))
        assert window['cache_counts']['formal_requests']==counts
    if 'fast_pixels_audit.json' in paths:
        audit=prior.read(paths['fast_pixels_audit.json'])
        assert audit['gate']['exact'] and audit['gate']['natural_native_comparisons']==11
        assert len(audit['formal_request_receipts'])==counts
        verify_receipts(audit['formal_request_receipts'])
        window['fast_pixel_counts']=dict(screens=audit['gate']['natural_native_comparisons'],
                                         images=audit['actual_packed_images'],requests=counts)
    if 'visual_miss_audit.json' in paths:
        audit=prior.read(paths['visual_miss_audit.json'])
        assert audit['totals']['nine_image_requests']==len(audit['receipts'])
        verify_receipts(audit['receipts'])
        window['visual_miss_counts']=audit['totals']
    if 'cublaslt_audit.json' in paths:
        audit=prior.read(paths['cublaslt_audit.json'])
        assert len(audit['formal_request_receipts'])==counts
        verify_receipts(audit['formal_request_receipts'])
        window['cublaslt_counts']=dict(routes=audit['route_counts'],cached_projections=audit['install']['loaded_selected_projections'],
            extra_resident_mib=audit['install']['extra_resident_mib'],compiled_library_sha256=audit['install']['compiled_library_sha256'])
    if 'marlin_audit.json' in paths:
        audit=prior.read(paths['marlin_audit.json'])
        rows=audit['formal_request_receipts']
        assert len(rows)==counts and audit['sampled_projection_vectors']==144*3
        assert audit['actual_decode_replays']==sum(r['decode_forwards'] for c in source_cases.values() for r in c['requests'])
        verify_receipts(rows)
        setup=prior.ROOT/audit['install_source']
        assert setup.parent==service and prior.sha(setup)==audit['install_sha256']
        window['marlin_counts']=dict(install=prior.source(setup),actual_decode_replays=audit['actual_decode_replays'],
            native_prefill_projections=sum(r['native_prefill_projections'] for r in rows),
            extra_resident_mib=audit['extra_resident_mib'],sampled_projection_vectors=audit['sampled_projection_vectors'],
            max_abs=audit['max_abs'],max_relative_l2=audit['max_relative_l2'])
    for family in ('combo0compact','combo12','combo23'):
        if f'{family}_audit.json' not in paths:
            continue
        audit=prior.read(paths[f'{family}_audit.json'])
        rows=audit['formal_request_receipts']
        setup=service/f'w4a16_{family}_install.json'
        assert len(rows)==counts and prior.sha(setup)==audit['setup_sha256']
        assert sum(r['selected_gate_projections'] for r in rows)==audit['actual_gate_projections']
        assert audit['actual_decode_replays']==sum(r['decode_forwards'] for c in source_cases.values() for r in c['requests'])
        verify_receipts(rows)
        if family=='combo0compact':
            assert audit['gate_cache_mib']==0 and audit['actual_gate_projections']==0
            verify_receipts([dict(source=r['marlin_request'],sha256=r['marlin_sha256']) for r in rows])
        window[family+'_counts']=dict(install=prior.source(setup),backend=audit['active_gate_backend'],
            extra_resident_mib=audit['combined_resident_mib'],selected_prefill_projections=audit['actual_gate_projections'],
            native_prefill_projections=sum(r['native_prefill_projections'] for r in rows),
            native_gate_compact_activations=audit['actual_native_gate_compact_silu'],
            actual_decode_replays=audit['actual_decode_replays'],max_relative_l2=audit['max_decode_vector_relative_l2'])
    if 'fused36_audit.json' in paths:
        audit=prior.read(paths['fused36_audit.json'])
        rows=audit['formal_request_receipts']
        setup=service/'w4a16_fused36_install.json'
        assert len(rows)==counts and prior.sha(setup)==audit['install_sha256']
        assert sum(r['actual_fused_gates'] for r in rows)==audit['actual_fused_gates']
        assert audit['actual_native_decode_replays']==sum(r['decode_forwards'] for c in source_cases.values() for r in c['requests'])
        verify_receipts(rows)
        window['fused36_counts']=dict(install=prior.source(setup),extra_resident_mib=audit['extra_resident_mib'],
            actual_fused_gates=audit['actual_fused_gates'],actual_native_decode_replays=audit['actual_native_decode_replays'])
    if 'host_shared_audit.json' in paths:
        audit=prior.read(paths['host_shared_audit.json'])
        requests=audit['formal_request_receipts']
        assert len(requests)==counts
        for item in requests:
            i=item['index']; folder=raw_path.parent/'service'
            assert prior.sha(folder/f'host_shared_request_{i:04d}.json')==item['request_sha256']
            assert prior.sha(folder/f'host_shared_verified_{i:04d}.json')==item['post_request_sha256']
        assert sum(item['avoided_full_pixel_clones'] for item in requests)==audit['avoided_full_pixel_clones']
        window['host_shared_counts']=dict(requests=counts,avoided_full_pixel_clones=audit['avoided_full_pixel_clones'])


def candidate_choice(method):
    metrics=method['metrics']; comparisons=method['comparisons']
    feasible=['baseline']+[v for v,c in comparisons.items() if not c['successes_lost'] and not metrics[v]['errors']]
    def costs(v):
        s=metrics[v]
        return s['http_s']['p50'],s['http_s']['p95'],s['http_s']['mean'],s['peak_mib']
    points={v:costs(v) for v in feasible}
    pareto=[k for k,cost in points.items() if not any(
        other!=cost and all(x<=y for x,y in zip(other,cost)) for other in points.values())]
    exact=[v for v in feasible if v=='baseline' or comparisons[v]['matching_cases']['complete_semantic_trajectory_sha256']==4]
    def balance(v):
        ratios=[metrics[v]['http_s'][k]/metrics['baseline']['http_s'][k] for k in ('p50','p95','mean')]
        return max(ratios),metrics[v]['peak_mib'],metrics[v]['http_s']['mean']
    meets=[v for v in feasible if balance(v)[0]<.90]
    return dict(fastest=min(pareto,key=costs),fastest_exact_trajectory=min(exact,key=costs),
                balanced=min(feasible,key=balance),balanced_exact_trajectory=min(exact,key=balance),
                lowest_peak_all_three_above_10pct=min(meets,key=lambda v:(metrics[v]['peak_mib'],balance(v))) if meets else None,
                pareto=sorted(pareto,key=costs),eligible=feasible,
                rule='Retain all original successes and zero request errors. Balanced choice maximizes the smallest reduction in P50, P95 and mean; ties use lower peak MiB then lower mean. Also report lowest P50 and the lowest peak achieving >10% for all three.')


def build(runs,methods,screened=(),progress=False):
    per_method={m:[] for m in methods}
    excluded=[]; inputs=[]; registered=prior.read(prior.PILOT)['episodes'][:4]
    for run in runs:
        protocol=prior.read(run/'protocol.json')
        arm=protocol['variant']
        assert protocol['stage']=='pilot4' and protocol['windows']==[registered] and arm in LABEL
        inputs.append(prior.source(run/'protocol.json'))
        for m in methods:
            if m not in protocol['algorithms']:
                continue
            accepted=run/m/'chunk01/accepted.json'
            for failure in sorted((run/m/'chunk01').glob('attempt*/failure.json')):
                raw=prior.read(failure)
                excluded.append(dict(method=m,label=LABEL[arm],status='failed_attempt',reason=raw.get('error') or raw.get('reason') or '窗口未验收',
                    source=prior.source(failure)))
            if accepted.exists():
                per_method[m].append(run)
            elif not any(x['source']['path'].startswith(prior.rel(run/m)+'/') for x in excluded):
                status_file=run/'status.json'
                if not progress:
                    raise ValueError(f'{m} {arm}: four cases have not been accepted; use --progress or omit unfinished run')
                excluded.append(dict(method=m,label=LABEL[arm],status='unaccepted',reason='尚无该算法的完整四例验收回执',
                    source=prior.source(status_file if status_file.exists() else run/'protocol.json')))
    for label,p,reason in screened:
        path=(prior.ROOT/p).resolve()
        assert path.is_relative_to(prior.ROOT)
        excluded.append(dict(method='screen',label=label,status='screen_only',reason=reason,source=prior.source(path)))
    result=dict(stage='pilot4',status='partial' if any(e['status']=='unaccepted' for e in excluded) else 'complete_for_selected_arms',
        generated_utc=datetime.now(timezone.utc).isoformat(),summary_source=prior.source(Path(__file__).resolve()),
        case_ids=registered,run_sources=inputs,excluded=excluded,methods={})
    # measured() verifies frozen source snapshots, every actual timed request,
    # stage accounting (including logits), episode outputs and GPU window.
    saved=prior.LABEL
    try:
        prior.LABEL=LABEL
        for m,paths in per_method.items():
            r=prior.build('pilot4',[m],paths)['methods'][m]
            assert r['reference_arm']=='baseline', 'Supply the contemporaneous four-case baseline.'
            for arm,data in r['sources'].items():
                if arm=='historical':
                    continue
                assert len(data['windows'])==1
                supplement(data['windows'][0],arm,data['cases'])
            for arm,c in r['comparisons'].items():
                for eid,pair in c['pairs'].items():
                    old=r['sources']['baseline']['cases'][eid]['requests']
                    new=r['sources'][arm]['cases'][eid]['requests']
                    baseline={req['step']:req for req in old}
                    pair['first_changed_output_on_same_input']=next((
                        req['step'] for req in new if req['step'] in baseline and
                        baseline[req['step']]['input_sha256']==req['input_sha256'] and
                        baseline[req['step']]['output_sha256']!=req['output_sha256']),None)
            r['matched_arm_comparisons']=[]
            for first,second,description in MATCHED_ARMS:
                if first in r['sources'] and second in r['sources']:
                    c=prior.compare(r['sources'][first]['cases'],r['sources'][second]['cases'])
                    c.update(before_arm=first,after_arm=second,description=description,
                             peak_mib_delta=r['metrics'][second]['peak_mib']-r['metrics'][first]['peak_mib'])
                    c['stage_savings_ms']={key:r['metrics'][first]['stages'][key]-r['metrics'][second]['stages'][key]
                        for key in ('vision_ms','language_prefill_ms','decode_ms','residual_ms','total_ms')}
                    r['matched_arm_comparisons'].append(c)
            r['recommendation']=candidate_choice(r)
            result['methods'][m]=r
    finally:
        prior.LABEL=saved
    return result


def names(values):
    return '、'.join(str(x) for x in values) or '无'


def window_bounds(data):
    window,=data['windows']
    raw=prior.read(prior.ROOT/window['result']['path'])
    start,end=(datetime.fromisoformat(raw[k]) for k in ('started_utc','completed_utc'))
    assert start.tzinfo and end.tzinfo and end>start
    return start,end


def same_input_output_http(reference,candidate,expected):
    pairs=[]
    per_case={}
    assert reference.keys()==candidate.keys()
    for episode,old in reference.items():
        new=candidate[episode]
        assert old['trajectory_id']==new['trajectory_id']
        before={r['step']:r for r in old['requests']}
        count=0
        for row in new['requests']:
            prev=before.get(row['step'])
            if not prev or prev['input_sha256']!=row['input_sha256'] or prev['output_sha256']!=row['output_sha256']:
                continue
            pairs.append(dict(episode=episode,trajectory=old['trajectory_id'],step=row['step'],
                              input_sha256=row['input_sha256'],output_sha256=row['output_sha256'],
                              baseline_http_s=prev['http_s'],candidate_http_s=row['http_s'],
                              baseline_timing_index=prev['timing_index'],candidate_timing_index=row['timing_index']))
            count+=1
        per_case[episode]=count
    assert len(pairs)==sum(per_case.values())==expected
    if not pairs:
        return dict(n=0,per_case=per_case,pairs=[])
    before=prior.distribution([p['baseline_http_s'] for p in pairs])
    after=prior.distribution([p['candidate_http_s'] for p in pairs])
    return dict(n=len(pairs),per_case=per_case,baseline_http_s=before,candidate_http_s=after,
                reductions_pct={k:(1-after[k]/before[k])*100 for k in ('p50','p95')},pairs=pairs)


def attach_repeat(primary,runs):
    repeat=build(runs,list(primary['methods']))
    assert repeat['case_ids']==primary['case_ids']
    assert not {s['path'] for s in primary['run_sources']}&{s['path'] for s in repeat['run_sources']}
    for method,second in repeat['methods'].items():
        first=primary['methods'][method]
        variant,=second['comparisons']
        assert variant==first['recommendation']['balanced'], (method,variant,first['recommendation']['balanced'])
        old,new=first['sources'],second['sources']
        # The same four cases and per-arm policy must be retained. Establish
        # the real execution order from the evaluator, separately per method.
        for arm in ('baseline',variant):
            a,=old[arm]['windows']; b,=new[arm]['windows']
            assert a['case_ids']==b['case_ids']==primary['case_ids']
            assert a['receipt']['path']!=b['receipt']['path']
            first_manifest,next_manifest=(prior.read(prior.ROOT/w['manifest']['path']) for w in (a,b))
            assert first_manifest==next_manifest
            first_launch,next_launch=(prior.read(prior.ROOT/w['launch']['path']) for w in (a,b))
            assert all(first_launch.get(k)==next_launch.get(k) for k in
                ('sources_sha256','extra_sources_sha256','model_weights_sha256','model_config_sha256','engine','recipe','candidate_environment'))
        old_base,old_variant=window_bounds(old['baseline']),window_bounds(old[variant])
        new_base,new_variant=window_bounds(new['baseline']),window_bounds(new[variant])
        assert old_base[1]<=old_variant[0] and old_variant[1]<new_variant[0] and new_variant[1]<=new_base[0],method
        second['retest_of']=variant
        second['window_order_utc']={k:[t.isoformat() for t in val] for k,val in (
            ('first_baseline',old_base),('first_candidate',old_variant),('repeat_candidate',new_variant),('repeat_baseline',new_base))}
        second['same_arm_across_rounds']={arm:prior.compare(old[arm]['cases'],new[arm]['cases']) for arm in ('baseline',variant)}
        second['same_input_and_output_http']={name:same_input_output_http(r['sources']['baseline']['cases'],
            r['sources'][variant]['cases'],r['comparisons'][variant]['same_output_among_matched'])
            for name,r in (('first',first),('repeat',second))}
    primary['reverse_order_retest']=repeat


def retest_markdown(report):
    repeat=report['reverse_order_retest']
    lines=['## 入选方案的独立复测','',
        '两次都评测案例 '+names(report['case_ids'])+'。首次先运行同权重原版，复测先运行入选方案。'
        '已逐算法核对评测器窗口的起止时间与四例顺序。每个窗口分别按正式请求重算分位数和均值。','']
    for method,second in repeat['methods'].items():
        first=report['methods'][method]; arm=second['retest_of']
        first_gain=first['comparisons'][arm]['http_reduction_pct']
        next_gain=second['comparisons'][arm]['http_reduction_pct']
        keys=('p50','p95','mean')
        worst=min(min(first_gain[k],next_gain[k]) for k in keys)
        scope=('两次运行的三项降幅均超过 10%' if worst>10 else
               '两次运行的三项时延均缩短' if worst>0 else '两次运行中有指标未能重复观察到提速')
        lines.extend(['### '+method.upper()+' W4A16','',
            f"**入选方案为{LABEL[arm]}。** {scope}。首次 P50、P95、均值降幅分别为 "
            f"{first_gain['p50']:+.2f}%、{first_gain['p95']:+.2f}%、{first_gain['mean']:+.2f}%，复测分别为 "
            f"{next_gain['p50']:+.2f}%、{next_gain['p95']:+.2f}%、{next_gain['mean']:+.2f}%。",'',
            '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |','|---|---:|---:|---:|---:|---:|'])
        for title,r,k in (('首次',first,'baseline'),('首次',first,arm),('复测',second,arm),('复测',second,'baseline')):
            m=r['metrics'][k]
            lines.append(f"| {title} · {LABEL[k]} | {m['sr']:.0%} | {m['spl']:.4f} | {m['http_s']['p50']:.3f} | "
                         f"{m['http_s']['p95']:.3f} | {m['peak_mib']:.0f} |")
        lines+=['','| 轮次 | 正式请求（原版 / 入选） | 原版 / 入选单步总时延均值（毫秒） | P50 / P95 / 均值降幅 | 保留原成功案例 | 原成功变失败 / 原失败变成功 | 输出 / 动作 / 轨迹一致（例） | 同输入请求 / 输出一致 |',
                '|---|---:|---:|---:|---|---|---:|---:|']
        for title,r in (('首次',first),('复测',second)):
            m=r['metrics']; c=r['comparisons'][arm]; h=c['matching_cases']; reductions=c['http_reduction_pct']
            kept=[e for e,x in r['sources']['baseline']['cases'].items() if x['success'] and e not in c['successes_lost']]
            lines.append(f"| {title} | {m['baseline']['requests']} / {m[arm]['requests']} | "
                         f"{m['baseline']['http_s']['mean']*1000:.2f} / {m[arm]['http_s']['mean']*1000:.2f} | "
                         f"{reductions['p50']:+.2f}% / {reductions['p95']:+.2f}% / {reductions['mean']:+.2f}% | "
                         f"{names(kept)} | {names(c['successes_lost'])} / {names(c['successes_gained'])} | "
                         f"{h['model_outputs_sha256']} / {h['action_sequence_sha256']} / {h['complete_semantic_trajectory_sha256']} | "
                         f"{c['matched_requests']} / {c['same_output_among_matched']} |")
        match=second['same_arm_across_rounds']
        lines+=['',f"同配置两次运行之间，原版完整轨迹一致 {match['baseline']['matching_cases']['complete_semantic_trajectory_sha256']}/4，"
                f"入选方案一致 {match[arm]['matching_cases']['complete_semantic_trajectory_sha256']}/4。"
                f"[复测入选窗口](../{second['sources'][arm]['windows'][0]['result']['path']}) · "
                f"[复测原版窗口](../{second['sources']['baseline']['windows'][0]['result']['path']})",'']
        lines+=['| 同输入、同返回文本的请求 | 配对数 | 原版单步延迟 P50（秒）↓ | 入选单步延迟 P50（秒）↓ | P50 降幅 | 原版单步延迟 P95（秒）↓ | 入选单步延迟 P95（秒）↓ | P95 降幅 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        for key,title in (('first','首次'),('repeat','复测')):
            paired=second['same_input_and_output_http'][key]
            if not paired['n']:
                lines.append(f'| {title} | 0 | — | — | — | — | — | — |')
                continue
            a,b,g=paired['baseline_http_s'],paired['candidate_http_s'],paired['reductions_pct']
            lines.append(f"| {title} | {paired['n']} | {a['p50']:.3f} | {b['p50']:.3f} | {g['p50']:+.2f}% | "
                         f"{a['p95']:.3f} | {b['p95']:.3f} | {g['p95']:+.2f}% |")
        lines+=['','在同一权重和请求配置下，逐项匹配案例、轨迹编号、步号、完整请求文本、顺序一致的全部图像指纹、图像数、输入 Token 数与原始返回文本。'
                '两列时延均取自这组共同请求，其中已包含相应轮次原版与候选实际发生的 HTTP 耗时。','']
    return lines


def cache_ablation(metrics,sources):
    pairs=[
        ('baseline','cache','启用图像与预处理缓存'),
        ('cache','combined','在原缓存上叠加 Decode 布局与短 Prefill 分块'),
        ('cache','cache_fast','在原缓存上启用快速预处理'),
        ('cache_fast','cache_wide_fast','扩大主机预处理缓存'),
        ('cache_fast','host_shared_64','在 64 槽主机缓存上共享只读张量'),
        ('cache_wide_fast','host_shared','在 200 槽主机缓存上共享只读张量'),
        ('visual_miss_fast','visual_miss_wide_fast','在同一 GPU 视觉路径上扩大主机预处理缓存'),
        ('cache_wide_fast','visual_miss_wide_fast','在同一宽缓存上启用 GPU 视觉缓存并仅上传缺失图像'),
        ('cache_fast','lt_cache_fast','在同一图像路径上启用长 Prefill cuBLASLt'),
        ('baseline','marlin','启用单 Token Marlin Decode'),
        ('cache_fast','marlin_cache_fast','在相同主机图像缓存上启用单 Token Marlin Decode'),
        ('visual_miss_wide_fast','marlin_visual_miss_wide_fast','在相同 GPU 视觉路径上启用单 Token Marlin Decode'),
        ('marlin','combo23','在单 Token Marlin Decode 上叠加 23 层长 Prefill 优化'),
        ('marlin_visual_miss_wide_fast','combo23_visual_miss_wide_fast','在相同 Marlin 与 GPU 视觉路径上叠加 23 层长 Prefill 优化'),
        (MARLIN_VISUAL,COMBO12_VISUAL,'在相同 Marlin 与 GPU 视觉路径上加入 12 层融合与其余层连续写出'),
        (COMBO12_VISUAL,COMBO_VISUAL,'在相同 Marlin 与 GPU 视觉路径上将融合范围由 12 层扩大到 23 层'),
        ('visual_miss_wide_fast','fused36_visual_miss_wide_fast','在相同 GPU 视觉路径及原 Decode 上启用 36 层长 Prefill 门控融合'),
    ]
    lines=[]
    for first,second,description in pairs:
        if first not in metrics or second not in metrics:
            continue
        left,right=sources[first]['cases'],sources[second]['cases']
        if any(left[e]['traces']!=right[e]['traces'] for e in left):
            continue
        before=metrics[first]['http_s']['mean']*1000
        after=metrics[second]['http_s']['mean']*1000
        delta=before-after
        lines.append(f"| {description} | {before:.2f} | {after:.2f} | {delta:+.2f} |")
    if not lines:
        return []
    return ['| 配置调整 | 调整前单步总时延（毫秒） | 调整后单步总时延（毫秒） | 节省时间（毫秒） |',
        '|---|---:|---:|---:|',*lines,'','这里列出的每对配置均已核对四例的输出、动作及轨迹一致。单步总时延为各自窗口的请求均值。负值表示调整后的窗口更慢，数值也包含不同运行窗口之间的波动。','']


def markdown(report):
    lines=['# W4A16 同四例导航优化对比','',
        '全部方案使用案例 '+names(report['case_ids'])+'，按同一份策略执行到自然结束或步数上限，每组保留失败案例。下表均以同期复测、同权重的原 W4A16 为基线。','',
        '设备为 RTX 4070 Ti 12 GB。SimpleVLN Qwen3-VL 4B 在 LMDeploy 0.11.1 上以单请求、进程内 UniExecutor 运行，'
        'AWQ、GPTQ 各用本组冻结的 W4 权重与 FP16 激活。各服务共用导航策略、视觉历史和 Token 预算。'
        '[项目硬件与模型记录](navigation_w4a16_optimization_method_20261112.md)','']
    if report['status']=='partial':
        lines+=['本次为阶段汇总。尚无完整四例验收回执的算法与配置列在文末。','']
    if 'reverse_order_retest' in report:
        lines+=retest_markdown(report)
    for m,row in report['methods'].items():
        ms={k:v for k,v in row['metrics'].items() if k!='historical'}
        comparisons=row['comparisons']; pick=row['recommendation']['fastest']; name=m.upper()
        lines+=['## '+name+' W4A16 首轮候选对比','']
        choice=row['recommendation']
        chosen=choice['balanced']
        exact_choice=choice['balanced_exact_trajectory']
        criteria=[('保留全部原成功案例',chosen),('同时保持逐步输出、动作和完整轨迹一致',exact_choice)]
        if chosen==exact_choice:
            criteria=[('要求原成功案例全部保留，或进一步要求四例逐步输出、动作及完整轨迹全部一致',chosen)]
        for criterion,arm in criteria:
            gains={k:(1-ms[arm]['http_s'][k]/ms['baseline']['http_s'][k])*100 for k in ('p50','p95','mean')}
            lines.extend([f"**{criterion}时，兼顾单步延迟 P50、P95 和均值的方案为{LABEL[arm]}。** "
                f"三项降幅分别为 {gains['p50']:.2f}%、{gains['p95']:.2f}%、{gains['mean']:.2f}%，峰值显存 {ms[arm]['peak_mib']:.0f} MiB。",''])
        low=choice['lowest_peak_all_three_above_10pct']
        if low and low!=chosen:
            lines.extend([f"在三项时延都下降超过 10% 的方案中，{LABEL[low]}的实测峰值显存最低，为 {ms[low]['peak_mib']:.0f} MiB。",''])
        if pick=='baseline':
            lines+=['在保留全部原成功案例、请求无错误的配置中，同期基线的单步延迟 P50 最低。','']
        else:
            c=comparisons[pick]; d=c['http_reduction_pct']; st=ms[pick]; old=ms['baseline']
            lines+=[f"**四例中 P50 最低的是{LABEL[pick]}。** 原成功案例全部保留，单步延迟 P50 从 {old['http_s']['p50']:.3f} 秒降至 {st['http_s']['p50']:.3f} 秒，降幅 {d['p50']:.2f}%。"
                f" P95 降幅 {d['p95']:+.2f}%，均值降幅 {d['mean']:+.2f}%，峰值显存从 {old['peak_mib']:.0f} 变为 {st['peak_mib']:.0f} MiB。"
                f"完整语义轨迹一致 {c['matching_cases']['complete_semantic_trajectory_sha256']}/4。",'']
            alternatives=[v for v in row['recommendation']['pareto'] if ms[v]['peak_mib']<st['peak_mib']]
            if alternatives:
                alt=min(alternatives,key=lambda v:ms[v]['http_s']['p50'])
                a=ms[alt]
                lines += [f"同样保留原成功案例的{LABEL[alt]}少用 {st['peak_mib']-a['peak_mib']:.0f} MiB 峰值显存，"
                    f"P50 相差 {(a['http_s']['p50']-st['http_s']['p50'])*1000:.2f} 毫秒，P95 为 {a['http_s']['p95']:.3f} 秒。",'']
            exact=row['recommendation']['fastest_exact_trajectory']
            if exact!=pick:
                e=ms[exact]
                lines.extend([f"若同时要求四例的每一步输出、动作及完整轨迹与基线一致，P50 最低的是{LABEL[exact]}，"
                    f"其 P50/P95 为 {e['http_s']['p50']:.3f}/{e['http_s']['p95']:.3f} 秒，峰值显存 {e['peak_mib']:.0f} MiB。",''])
            else:
                lines.extend(['同时要求四例逐步输出、动作和完整轨迹一致时，这一配置仍是 P50 最低的方案。',''])
            lines+=[f"相对同组基线，P50 降幅{'超过' if d['p50']>10 else '未超过'} 10%，P95 降幅{'超过' if d['p95']>10 else '未超过'} 10%。",'']
            gains=[c['pairs'][eid]['p50_reduction_pct'] for eid in report['case_ids']]
            lines.extend([f"逐案例计算 P50 时，{sum(x>0 for x in gains)}/4 例耗时缩短，各例降幅为 "
                +'、'.join(f"{eid} {value:+.2f}%" for eid,value in zip(report['case_ids'],gains,strict=True))+'。',''])
            cases=row['sources'][pick]['cases']
            seconds,eid,step=max((req['http_s'],eid,req['step']) for eid,case in cases.items() for req in case['requests'])
            lines.extend([f"长尾方面，P99 从 {old['http_s']['p99']:.3f} 变为 {st['http_s']['p99']:.3f} 秒。"
                f"基线最慢请求为 {old['http_s']['maximum']:.3f} 秒，此配置最慢请求为 {seconds:.3f} 秒"
                f"（案例 {eid}，步骤 {step}）。[逐步原始记录](../{cases[eid]['steps_source']['path']})",''])
        lines+=['| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
                '|---|---:|---:|---:|---:|---:|']
        for arm,s in ms.items():
            lines.append(f"| {LABEL[arm]} | {s['sr']:.0%} | {s['spl']:.4f} | {s['http_s']['p50']:.3f} | {s['http_s']['p95']:.3f} | {s['peak_mib']:.0f} |")
        successes=[e for e in report['case_ids'] if row['sources']['baseline']['cases'][e]['success']]
        old_cases=row['sources']['baseline']['cases']
        failed_work=sum(len(old_cases[e]['requests']) for e in report['case_ids'] if e not in successes)
        lines+=['',f"同期基线成功 {len(successes)}/4 例，案例编号为 {names(successes)}。"
            f"失败案例占基线正式请求的 {failed_work}/{ms['baseline']['requests']} 次（{failed_work/ms['baseline']['requests']:.1%}），"
            '因此总体单步延迟较多反映这些较长轨迹的请求。','',
            '| 配置 | 成功数 | 保留的原成功案例 | 原成功变失败 | 原失败变成功 | 输出一致 / 动作一致 / 轨迹一致（例） | 同输入配对请求数 / 其中输出一致数 | P50 / P95 / 均值降幅 |',
            '|---|---:|---|---|---|---:|---:|---:|']
        for arm,c in comparisons.items():
            st=ms[arm]; h=c['matching_cases']; d=c['http_reduction_pct']
            lines.append(f"| {LABEL[arm]} | {st['successes']}/4 | {names(e for e in successes if e not in c['successes_lost'])} | {names(c['successes_lost'])} | {names(c['successes_gained'])} | "
                f"{h['model_outputs_sha256']} / {h['action_sequence_sha256']} / {h['complete_semantic_trajectory_sha256']} | {c['matched_requests']} / {c['same_output_among_matched']} | "
                f"{d['p50']:+.2f}% / {d['p95']:+.2f}% / {d['mean']:+.2f}% |")
        lines.append('')
        for arm,c in comparisons.items():
            ids=c['mismatch_case_ids']['complete_semantic_trajectory_sha256']
            if ids:
                line=f"{LABEL[arm]}的轨迹变化出现在案例 {names(ids)}。"
                first=[(e,c['pairs'][e]['first_changed_output_on_same_input']) for e in ids]
                first=[f"{e} 的第 {step} 步" for e,step in first if step is not None]
                if first:
                    line+='在完全相同的模型输入上，首次观察到不同输出的位置为案例'+'、'.join(first)+'。'
                if c['strict_matched_http']:
                    t=c['strict_matched_http']
                    line+=f"限定相同案例、步骤和模型输入后，配对请求的 P50/P95 降幅为 {t['p50_reduction_pct']:+.2f}%/{t['p95_reduction_pct']:+.2f}%。"
                lines.extend([line,''])
        lines+=['| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for arm,s in ms.items():
            p=s['stages']
            lines.append(f"| {LABEL[arm]} | {p['tokens']:.4f} | {p['vision_ms']:.2f} | {p['language_prefill_ms']:.2f} | "
                f"{p['forwards_per_request']:.4f} × {p['decode_ms_per_forward']:.4f} ≈ {p['decode_ms']:.2f} | {p['residual_ms']:.2f} | {p['total_ms']:.2f} |")
        lines+=['',*cache_ablation(ms,row['sources'])]
        if row['matched_arm_comparisons']:
            lines+=['| 配置调整 | 成功数（前 → 后） | 原成功变失败 / 原失败变成功 | 输出 / 动作 / 轨迹一致（例） | 同输入请求 / 输出一致 | 同输入 P50 / P95 降幅 | 峰值显存增量（MiB） |',
                    '|---|---:|---|---:|---:|---:|---:|']
            for c in row['matched_arm_comparisons']:
                first,second=c['before_arm'],c['after_arm']
                h=c['matching_cases']; t=c['strict_matched_http']
                gains=f"{t['p50_reduction_pct']:+.2f}% / {t['p95_reduction_pct']:+.2f}%" if t else '无配对'
                lines.append(f"| {c['description']} | {ms[first]['successes']} → {ms[second]['successes']} | "
                    f"{names(c['successes_lost'])} / {names(c['successes_gained'])} | {h['model_outputs_sha256']} / "
                    f"{h['action_sequence_sha256']} / {h['complete_semantic_trajectory_sha256']} | {c['matched_requests']} / "
                    f"{c['same_output_among_matched']} | {gains} | {c['peak_mib_delta']:+.0f} |")
            lines+=['','同输入配对要求案例、步骤、请求文本、图像指纹及输入 Token 数同时相同。各行分别以调整前配置的成功案例检查得失。','']
            for c in row['matched_arm_comparisons']:
                if c['before_arm']==MARLIN_VISUAL and c['after_arm'] in (COMBO12_VISUAL,COMBO_VISUAL) and c['matching_cases']['complete_semantic_trajectory_sha256']==4:
                    delta=c['stage_savings_ms']; n=12 if c['after_arm']==COMBO12_VISUAL else 23
                    lines+= [f"在同一 Marlin 与视觉路径上增加 {n} 层融合后，每个请求的语言 Prefill 节省 {delta['language_prefill_ms']:+.2f} 毫秒，"
                        f"未细分净差额节省 {delta['residual_ms']:+.2f} 毫秒，实测单步总时延均值节省 {delta['total_ms']:+.2f} 毫秒。",'']
        lines+=['','原始窗口及检查回执如下。','']
        for arm,data in row['sources'].items():
            if arm=='historical':
                continue
            w=data['windows'][0]
            links=[f"[窗口结果](../{w['result']['path']})"]
            audits=w.get('supplemental_audits',{})
            if w.get('kernel_audit'):
                links.append(f"[144 个投影的数值验证](../{w['kernel_audit']['install']['path']})")
            if 'cache_audit' in w and 'cache_audit.json' not in audits:
                links.append(f"[缓存验证](../{w['cache_audit']['path']})")
            for f,r in audits.items():
                title={'cache_audit.json':'缓存验证','visual_miss_audit.json':'缺失图像上传','fast_pixels_audit.json':'快速预处理',
                       'cublaslt_audit.json':'cuBLASLt 路由','host_shared_audit.json':'主机张量共享',
                       'marlin_audit.json':'Marlin Decode 路由','combo23_audit.json':'Marlin 与 23 层 Prefill 路由',
                       'combo12_audit.json':'Marlin 与 12 层 Prefill 路由',
                       'combo0compact_audit.json':'Marlin 与原 W4 门控连续写出路由',
                       'fused36_audit.json':'36 层 Prefill 门控融合验证'}[f]
                links.append(f"[{title}](../{r['path']})")
            detail=''
            if 'visual_miss_counts' in w:
                count=w['visual_miss_counts']
                detail+=f"九图请求实际上传 {count['uploaded_gpu_slots']}/{count['host_slots']} 个图像槽，少传 {count['avoided_bytes']/2**30:.2f} GiB 像素数据。"
            route=next((w[k] for k in ('marlin_counts','combo0compact_counts','combo12_counts','combo23_counts','fused36_counts','cublaslt_counts') if k in w),None)
            if route:
                detail+=f"语言内核额外常驻 {route['extra_resident_mib']:.2f} MiB，整卡采样峰值见上表。"
            elif w.get('kernel_audit'):
                detail+=f"Decode 权重重排额外常驻 {w['kernel_audit']['extra_resident_packed_mib']:.2f} MiB。"
            lines.append(f"- {LABEL[arm]}，{ms[arm]['requests']} 个正式模型请求。"+detail+' · '.join(links))
        lines.append('')
    if report['excluded']:
        lines+=['## 未验收的尝试与单项小测','']
        for item in report['excluded']:
            title='仅完成单项小测' if item['status']=='screen_only' else ('该次尝试未通过' if item['status']=='failed_attempt' else '尚未验收')
            reason=item['reason'].replace('\n',' ')[:650]
            lines.append(f"- {item['label']}（{item['method']}，{title}）。{reason}。[证据](../{item['source']['path']})")
        lines.append('')
    lines+=['## 统计口径','',
        'Marlin 在单 Token Decode 中重排 W4 权重，并使用 FP16 激活与 FP32 归约。服务启动时核对 144 个投影的全部权重值、缩放和零点。浮点运算次序可以改变少量输出值，因此另按四例原成功是否保留、逐步文本、动作及完整轨迹核验导航行为。','',
        '单步延迟为正式导航模型请求的 HTTP 往返耗时。P50、P95 和均值由每组全部正式请求重算。峰值显存取评测器窗口内约每 200 毫秒采样的整卡最大值，包含评测器预热，排除服务启动和退出前的尾请求。初筛对每种权重、每种配置各运行一个正式四例窗口，独立复测按轮次单列。','',
        '阶段时延单位为毫秒。Prefill、Decode 均含各自的输出层 Logits。语言 Prefill 含首个输出 Token 的 Logits。Decode 按实际模型前向次数统计，单次均时等于全组累计 Decode 耗时除以全组实际前向次数。未细分净差额为实测单步总时延扣除视觉、语言 Prefill 和 Decode 累计的差额。','',
        '先筛选原成功案例全部保留且请求无错误的配置。兼顾时延时，比较每种配置在 P50、P95 和均值中最小的那项降幅，优先选三项中最弱一项改善最多的方案，并列时优先使用更少峰值显存。同时给出 P50 最低的方案，并核对四例完整轨迹一致时的选择。正降幅表示耗时缩短，负降幅表示耗时增加。四个既有开发案例只用于筛选候选，原始输入、输出、动作及逐请求时延的对照均保存在配套 JSON。']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='append',required=True,help='Explicit four-case run directory; repeat for each arm')
    parser.add_argument('--repeat-run',action='append',default=[],help='Independent reverse-order candidate and baseline run directories')
    parser.add_argument('--screen',nargs=3,action='append',default=[],metavar=('LABEL','SOURCE','REASON'))
    parser.add_argument('--algorithms',nargs='+',choices=('awq','gptq'),default=['awq','gptq'])
    parser.add_argument('--progress',action='store_true',help='Report accepted methods and identify outstanding methods separately')
    parser.add_argument('--output-stem',default=OUT.name)
    args=parser.parse_args()
    assert Path(args.output_stem).name==args.output_stem and args.output_stem.startswith('navigation_w4a16_next_pilot_')
    result=build([prior.local_run(p) for p in args.run],args.algorithms,args.screen or SCREENS,args.progress)
    if args.repeat_run:
        attach_repeat(result,[prior.local_run(p) for p in args.repeat_run])
    out=OUT.with_name(args.output_stem)
    for ext,data in [('.json',json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'),('.md',markdown(result))]:
        path=out.with_suffix(ext); tmp=path.with_suffix(ext+'.tmp')
        tmp.write_text(data,encoding='utf8'); tmp.replace(path)
    print(out.with_suffix('.md'))


if __name__=='__main__':
    main()
