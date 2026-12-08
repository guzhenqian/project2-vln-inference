"""CPU-only paired W4A16 navigation latency/quality reports from accepted windows."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from navigation_precision_quality import verify_step
from summarize_w4a8_winner100_20261205 import (
    ENGINE, POLICY_FIELDS, ROOT, checked_result, close, compare, distribution, memory_window,
    object_sha, phase, read, rel, sha, source, summarize, trajectory,
)


BASE = ROOT/'reports/navigation_precision_newsystem_same100_20261201.json'
AUDIT = ROOT/'reports/navigation_w4a16_latency_baseline_audit_20261205.json'
ROSTER = ROOT/'data/baseline/navigation_repair_20261112/original100.json'
PILOT = ROOT/'data/baseline/navigation_repair_20261112/subset20.json'
RUN = ROOT/'logs/navigation_w4a16_latency_20261205'
LABEL = {'baseline':'同期基线', 'cache':'视觉与 JPEG 缓存', 'kernel':'语言内核优化', 'combined':'内核与缓存组合'}


def scan_case(ep, stepfile, locations, expected_trajectory, reference_steps_sha):
    assert sha(stepfile) == reference_steps_sha, stepfile
    steps = list(map(json.loads, stepfile.read_bytes().splitlines()))
    assert len(steps) == ep['steps']
    requests = []
    for i, step in enumerate(steps):
        assert step['step'] == i
        verify_step(step)
        if not step['model_called']:
            continue
        timing, index, reference = next(locations)
        assert timing.name == f'timing_{index:03d}.json'
        request = phase(timing.parent, index, step)
        time_sha = sha(timing)
        if reference:
            assert time_sha == reference['timing_sha256'] and i == reference['step']
            close(step['model_request_s'], reference['http_s'])
            assert request['decode_forwards'] == reference['decode_forwards']
        request.update(step=i, prompt_tokens=step['usage']['prompt_tokens'], timing_source=rel(timing), timing_sha256=time_sha,
            http_s=step['model_request_s'], tokens=step['usage']['completion_tokens'],
            input_sha256=object_sha([step['request_text'], step['request_image_sha256'],
                                    step['image_count'], step['usage']['prompt_tokens']]),
            output_sha256=object_sha(step['raw']), usage_finish_sha256=object_sha([step['usage'],step['finish_reason']]))
        requests.append(request)
    assert len(requests)==ep['actual_model_calls'] and sum(bool(s['error']) for s in steps)==ep['errors']
    evidence = trajectory(steps)
    assert evidence == expected_trajectory
    return dict(episode_id=str(ep['episode_id']), trajectory_id=str(ep['trajectory_id']), success=ep['success'],
        spl=ep['spl'], steps=ep['steps'], errors=ep['errors'], stop_source=ep['terminal_stop_source'],
        terminal_action=steps[-1]['action'], terminal_error=steps[-1].get('error'),
        http_s=distribution([r['http_s'] for r in requests]), steps_source=source(stepfile),
        requests=requests, traces={k:v for k,v in evidence.items() if k.endswith('_sha256')})


def historical(group, chosen):
    rows = defaultdict(list)
    for r in group['request_rows']:
        if r['episode_id'] in chosen:
            rows[r['episode_id']].append((ROOT/r['timing_source'],r['timing_index'],r))
    cases = {}
    for ep in group['cases']:
        eid = ep['episode_id']
        if eid in chosen:
            refs = iter(rows[eid])
            cases[eid] = scan_case(ep, ROOT/ep['steps_source'], refs, ep['trajectory'], ep['steps_sha256'])
            assert next(refs,None) is None
    assert set(cases) == set(chosen)
    windows = []
    for b in group['batches']:
        m = b['memory_window']
        if set(m['case_ids']) & chosen:
            assert sha(ROOT/m['source']) == m['sha256'] and m['target_interval_ms']==200
            windows.append(dict(case_ids=m['case_ids'], result={'path':b['source'],'sha256':b['source_sha256']},
                                memory=m, effective_engine=b['effective_engine'], recipe=b['recipe']))
    if len(cases)==100:
        s=summarize(cases)
        for key in ('mean','p50','p95','p99','maximum'):
            close(s['http_s'][key],group['http_s'][key])
        close(s['spl'], group['spl'])
        assert s['successes']==group['success_count'] and s['requests']==group['actual_model_calls']
    return dict(cases=cases,windows=windows)


def kernel_evidence(service, run, protocol, launch, model, cases):
    install_path=service/'w4a16_kernel_install.json'
    install=read(install_path)
    assert install['algorithm']==model and install['variant']=='blocked_w4_decode_and_short_prefill'
    assert install['activation_dtype']=='FP16' and install['original_quantization_groups_and_zeros']
    assert install['preserves_original_packed_buffers']
    selected,=launch['kernel_selection_sha256'].items()
    selection_file,digest=selected
    selection_path=run/'source_snapshot'/selection_file
    assert sha(selection_path)==digest==install['selection_sha256']==protocol['sha256'][selection_file]
    selection=read(selection_path)
    projections=install['projections']
    geometries=Counter((p['k'],p['n']) for p in projections)
    routes={(entry['k'],entry['n']):entry for entry in selection['groups'][model].values()}
    assert set(routes)==set(geometries) and all(n==36 for n in geometries.values())
    assert len(projections)==len({p['name'] for p in projections})==144
    assert all(p['packed_words_equal'] and p['decode_fp16_output_exact'] and p['bytes']==p['k']*p['n']//2 for p in projections)
    packed_bytes=sum(p['bytes'] for p in projections)
    assert packed_bytes==install['extra_resident_packed_bytes']
    close(packed_bytes/2**20,install['extra_resident_packed_mib'])
    short_shapes={shape for shape,route in routes.items() if route['short_packed'] is not None}
    assert {(p['k'],p['n']) for p in projections if p['short_prefill_shape_checked']}==short_shapes
    short_count=sum(geometries[shape] for shape in short_shapes)
    totals=Counter()
    for case in cases.values():
        for req in case['requests']:
            i=req['timing_index']
            path=service/f'w4a16_kernel_request_{i:04d}.json'
            observed=read(path)
            assert observed['index']==i and observed['decode_modules_observed_at_graph_capture']==len(projections)
            assert observed['actual_decode_replays']==req['decode_forwards']
            calls=observed['prefill_calls']
            assert set(calls)<= {'short_tuned','original'} and sum(calls.values())==len(projections)
            in_short_band=selection['short_min']<=req['prompt_tokens']<=selection['short_max']
            expected_short=short_count if in_short_band else 0
            assert calls.get('short_tuned',0)==expected_short
            assert calls.get('original',0)==len(projections)-expected_short
            req['kernel_receipt']=source(path)
            totals.update(formal_requests=1,short_prefill_requests=int(expected_short>0),prompt_ge2600_requests=int(req['prompt_tokens']>=2600),
                          prefill_original_calls=calls.get('original',0),prefill_short_tuned_calls=expected_short,
                          decode_graph_replays=observed['actual_decode_replays'])
    assert totals['formal_requests']==sum(len(c['requests']) for c in cases.values())
    return dict(install=source(install_path),selection=source(selection_path),
                exact_decode_projections=len(projections),short_prefill_shape_gates=len(short_shapes),
                extra_resident_packed_bytes=packed_bytes,extra_resident_packed_mib=packed_bytes/2**20,
                short_prompt_range=[selection['short_min'],selection['short_max']],observed_totals=dict(totals))


def cache_counts(audit, requests):
    jpeg={r['index']:r for r in audit['jpeg_inputs']}
    counts=Counter()
    for item,req in zip(audit['formal_request_receipts'],requests,strict=True):
        path=ROOT/item['source']
        assert item['sha256']==sha(path)
        v=read(path)
        i=v['request_index']
        assert i==req['timing_index']
        hits,slots=v['historical_hit_slots'],v['image_slots']
        assert 0<=hits<=slots and (hits==0 or v['cache_eligible'])
        counts.update(formal_requests=1,image_slots=slots,historical_hit_slots=hits,
                      eligible_queried_slots=slots if v['cache_eligible'] else 0,
                      historical_hit_distinct=v['historical_hit_distinct'],distinct_images=v['distinct_images'],
                      encoded_image_slots=v['native_encoded_image_slots'],
                      jpeg_decoded_hits=jpeg[i]['decoded_hits'],jpeg_prepared_hits=jpeg[i]['prepared_hits'])
    return dict(counts)


def measured(run, model, stage, roster, group):
    protocol = read(run/'protocol.json')
    assert protocol['stage']==stage and protocol['baseline_sha256']==sha(BASE)
    assert protocol['roster_sha256']==sha(ROSTER) and protocol['reuse_audit_sha256']==sha(AUDIT)
    assert all(sha(run/'source_snapshot'/p)==v for p,v in protocol['sha256'].items())
    ids = dict(zip(map(str,roster['episodes']),map(str,roster['trajectory_ids'])))
    variant = protocol['variant']
    assert model in protocol['algorithms'] and variant in LABEL
    completed = read(run/'result.json') if (run/'result.json').is_file() else None
    if completed is not None:
        assert completed['status'] == 'complete'
    windows, cases = [], {}
    for num, chunk in enumerate(protocol['windows'],1):
        receipt = run/model/f'chunk{num:02d}'/'accepted.json'
        rec = read(receipt)
        assert completed is None or rec in completed['windows']
        assert rec['algorithm']==model and rec['variant']==variant
        path = (ROOT/rec['result_relative_to_root']).resolve()
        assert path.is_relative_to(receipt.parent) and rec['episode_ids']==chunk
        raw = checked_result(path,rec['sha256'])
        folder,service=path.parent/'navigation',path.parent/'service'
        launch=read(service/'launch.json')
        effective=read(service/'effective_inprocess_engine.json')
        assert launch['variant']==variant and launch['group']==model+'_w4a16'
        assert launch['sources_sha256']==raw['source_sha256']
        assert all(protocol['sha256']['checks/'+name]==v for name,v in launch['sources_sha256'].items())
        assert group['recipe']==raw['recipe']==launch['recipe'] and group['model_weights_sha256']==launch['model_weights_sha256']==raw['model_weights_sha256']
        assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
        assert effective['effective_engine_config']['enable_mp_engine'] is False
        assert all(effective['effective_engine_config'][k]==v for k,v in ENGINE.items())
        manifest,summary=read(folder/'manifest.json'),read(folder/'summary.json')
        assert sha(folder/'manifest.json')==raw['manifest_sha256']
        assert all(manifest[k]==roster[k] for k in POLICY_FIELDS)
        assert manifest['episodes']==chunk and all(ids[str(e)]==str(t) for e,t in zip(chunk,manifest['trajectory_ids']))
        assert len(read(folder/'warmups.json'))==2 and raw['timing_start']==2
        assert raw['timing_navigation_first_actual_request']==4 and len(raw['episodes'])==len(chunk)
        specs=iter((service/f'timing_{i:03d}.json',i,None) for i in range(4,raw['timing_end_exclusive']))
        window_cases={}
        for ep,observed in zip(raw['episodes'], summary['episodes'],strict=True):
            eid=str(ep['episode_id'])
            assert eid==str(observed['episode_id']) and str(ep['trajectory_id'])==ids[eid] and eid not in cases
            steps=folder/f'episode_{eid}'/'steps.jsonl'
            window_cases[eid]=scan_case(ep,steps,specs,raw['trajectory_evidence'][eid],raw['step_files_sha256'][rel(steps)])
            case=window_cases[eid]
            success=int(case['terminal_action']=='STOP' and observed['terminal_stop_source']=='model' and
                        not case['terminal_error'] and observed['metrics']['distance_to_goal']<roster['success_distance_m'])
            assert ep['success']==success
            close(ep['spl'],success*observed['start_distance_m']/max(observed['start_distance_m'],observed['path_length_m']))
        assert next(specs,None) is None and set(window_cases)==set(map(str,chunk))
        metrics=summarize(window_cases)
        close(metrics['http_s']['p50'],raw['request_median_s'])
        close(metrics['http_s']['p95'],raw['request_p95_s'])
        close(metrics['spl'],raw['spl'])
        assert metrics['requests']==raw['actual_model_calls'] and metrics['errors']==raw['error_count']
        window=dict(case_ids=list(window_cases),result=source(path),receipt=source(receipt),
            launch=source(service/'launch.json'),effective_engine=source(service/'effective_inprocess_engine.json'),
            manifest=source(folder/'manifest.json'),memory=memory_window(folder,raw),recipe=launch['recipe'])
        probes=[]
        for i in range(2):
            gate_path=path.parent/f'natural_output_gate_{i}.json'
            gate=read(gate_path)
            assert gate['passed']
            probes.append(dict(source=source(gate_path),same_text=gate['paired_text_equal'],same_usage=gate['paired_usage_equal']))
        window['shape_checks_outside_measurement']=probes
        if variant in ('kernel','combined'):
            window['kernel_audit']=kernel_evidence(service,run,protocol,launch,model,window_cases)
        if variant in ('cache','combined'):
            ca=read(path.parent/'cache_audit.json')
            assert ca['numerical_gate_passed'] and len(ca['case_cache_reset_receipts'])==len(chunk)
            window['cache_audit']=source(path.parent/'cache_audit.json')
            window['cache_counts']=cache_counts(ca,(r for c in window_cases.values() for r in c['requests']))
        cases.update(window_cases)
        windows.append(window)
    return dict(cases=cases,windows=windows,protocol=source(run/'protocol.json'),
                run_complete_receipt=source(run/'result.json') if completed is not None else None)


def cohort(data, ids):
    return {eid:data['cases'][eid] for eid in ids}


def aggregate(data, ids):
    s=summarize(cohort(data,ids))
    windows=[w for w in data['windows'] if set(w['case_ids']).intersection(ids)]
    covered={i for w in windows for i in w['case_ids']}
    s['peak_mib']=max(w['memory']['peak_mib'] for w in windows) if covered==set(ids) else None
    return s


def compact_comparison(before,after,ids):
    out=compare(cohort(before,ids),cohort(after,ids))
    out.pop('before')
    out.pop('after')
    return out


def build(stage, methods, runpaths, controlpaths=()):
    base,roster,audit=read(BASE),read(ROSTER),read(AUDIT)
    assert audit['status']=='passed' and audit['source_sha256']==sha(BASE) and audit['roster_sha256']==sha(ROSTER)
    pilot=list(map(str,read(PILOT)['episodes'][:4]))
    ids=pilot if stage=='pilot4' else list(map(str,roster['episodes']))
    assert len(ids)==len(set(ids))==(4 if stage=='pilot4' else 100)
    report=dict(stage=stage,expected_cases=len(ids),roster=source(ROSTER),baseline=source(BASE),audit=source(AUDIT),methods={})
    for m in methods:
        group=base['groups'][m+'_w4a16']
        history=historical(group,set(ids))
        arms={}
        for run in runpaths:
            protocol=read(run/'protocol.json')
            if m not in protocol['algorithms']:
                continue
            variant=protocol['variant']
            assert variant not in arms, 'Multiple runs for one method/variant; select one explicit run'
            arms[variant]=measured(run,m,stage,roster,group)
            assert set(arms[variant]['cases'])==set(ids)
        assert arms, f'No completed {stage} arms for {m}'
        before=arms.get('baseline',history)
        ref='baseline' if 'baseline' in arms else 'historical'
        data={'historical':history,**arms}
        stats={name:aggregate(a,ids) for name,a in data.items()}
        for name in ('cache','combined'):
            if name in arms:
                stats[name]['cache_counts']=dict(sum((Counter(w['cache_counts']) for w in arms[name]['windows']),Counter()))
        result=dict(reference_arm=ref,metrics=stats,comparisons={},sources=data)
        if stage=='pilot4' and {'baseline','cache','kernel','combined'}<=arms.keys():
            changes=[]
            for prev,nxt in [('baseline','cache'),('cache','combined'),('baseline','kernel'),('kernel','combined')]:
                c=compact_comparison(arms[prev],arms[nxt],ids)
                p,q=stats[prev]['stages'],stats[nxt]['stages']
                changes.append(dict(before=prev,after=nxt,before_mean_ms=p['total_ms'],after_mean_ms=q['total_ms'],
                    saved_mean_ms=p['total_ms']-q['total_ms'],reduction_pct=c['http_reduction_pct']['mean'],
                    stage_saved_ms={k:p[k]-q[k] for k in ('vision_ms','language_prefill_ms','decode_ms','residual_ms')},
                    matched_inputs=c['matched_requests'],matching_cases=c['matching_cases']))
            result['paired_arm_changes']=changes
        if 'baseline' in arms:
            result['historical_to_rerun']=compact_comparison(history,arms['baseline'],ids)
        if stage=='same100':
            for run in controlpaths:
                protocol=read(run/'protocol.json')
                if m in protocol['algorithms']:
                    assert protocol['variant']=='baseline' and 'pilot_control' not in result
                    current=measured(run,m,'pilot4',roster,group)
                    result['pilot_control']=dict(source=current['protocol'],before=aggregate(history,pilot),
                        after=aggregate(current,pilot),comparison=compact_comparison(history,current,pilot))
        for name,a in arms.items():
            if name=='baseline':
                continue
            comparison=compact_comparison(before,a,ids)
            if stage=='same100':
                from navigation_w4a8_case_bootstrap_20261205 import paired_latency_ci
                comparison['case_bootstrap']=paired_latency_ci(*({k:[r['http_s'] for r in ds['cases'][k]['requests']]
                    for k in ids} for ds in (before,a)))
                comparison['subsets']={}
                for tag,chosen in [('pilot4',pilot),('other96',[k for k in ids if k not in pilot])]:
                    sub=compact_comparison(before,a,chosen)
                    comparison['subsets'][tag]=dict(n=len(chosen),before=aggregate(before,chosen),after=aggregate(a,chosen),
                        http_reduction_pct=sub['http_reduction_pct'],matching_cases=sub['matching_cases'])
            result['comparisons'][name]=comparison
        report['methods'][m]=result
    return report


def markdown(report):
    n=report['expected_cases']
    lines=[f'# W4A16 时延优化的 {n} 例闭环导航对比','',
        f'各方案使用同一批 {n} 条既有开发案例，保留失败导航。表中的成功率和 SPL 均按完整案例计算。','',
        '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
        '|---|---:|---:|---:|---:|---:|']
    def table_rows():
        for m,method in report['methods'].items():
            for name,metric in method['metrics'].items():
                if name=='historical' and method['reference_arm']=='baseline':
                    continue
                title='历史基线' if name=='historical' else LABEL[name]
                yield m.upper()+' W4A16 '+title,metric
    for label,s in table_rows():
        peak='—' if s['peak_mib'] is None else str(round(s['peak_mib']))
        lines.append(f"| {label} | {s['sr']:.1%} | {s['spl']:.4f} | {s['http_s']['p50']:.3f} | {s['http_s']['p95']:.3f} | {peak} |")
    lines+=['','单步延迟为所有正式模型请求的 HTTP 往返耗时，P50 和 P95 由逐请求记录重新计算。峰值显存为各完整评测窗口每约 200 毫秒采样的整卡最大值，包含环境启动和两次评测器预热，排除服务启动、形状检查和尾请求。'
        '历史四例分散在多个十例窗口，无法单独归属峰值时以“—”表示。','',
        '## 正确率、时延和长尾','','降幅取（优化前 − 优化后）÷ 优化前，正值表示加速，负值表示耗时增加。','']
    for m,method in report['methods'].items():
        for name,c in method['comparisons'].items():
            old,new=method['metrics'][method['reference_arm']],method['metrics'][name]
            d=c['http_reduction_pct']; h=c['matching_cases']
            lines+=[f"**{m.upper()} {LABEL[name]}** 优化前后分别成功 {old['successes']}/{n}、{new['successes']}/{n} 例。"
                f"P50、P95、均值降幅为 {d['p50']:.2f}%、{d['p95']:.2f}%、{d['mean']:.2f}%。"
                f"P99 从 {old['http_s']['p99']:.3f} 秒变为 {new['http_s']['p99']:.3f} 秒，最大值从 {old['http_s']['maximum']:.3f} 秒变为 {new['http_s']['maximum']:.3f} 秒。",'',
                f"正式请求前后为 {old['requests']}、{new['requests']} 次，质量错误分别为 {old['errors']}、{new['errors']}。"
                f"全部输出一致、全部动作一致及完整轨迹一致的案例分别为 {h['model_outputs_sha256']}/{n}、{h['action_sequence_sha256']}/{n}、{h['complete_semantic_trajectory_sha256']}/{n}。"
                f"同一案例、步骤及输入能配对 {c['matched_requests']} 次，其中 {c['same_output_among_matched']} 次返回相同输出。",'']
            if h['complete_semantic_trajectory_sha256']<n:
                ids='、'.join(c['mismatch_case_ids']['complete_semantic_trajectory_sha256'])
                lines += [f'轨迹出现差异的案例为 {ids}。整体时延包含闭环工作量变化。','']
                if c['strict_matched_http']:
                    t=c['strict_matched_http']
                    lines += [f"仅统计同输入请求时，P50、P95 降幅为 {t['p50_reduction_pct']:.2f}%、{t['p95_reduction_pct']:.2f}%。",'']
            if 'case_bootstrap' in c:
                b=c['case_bootstrap']
                ci50,ci95=b['p50']['ci95_pct'],b['p95']['ci95_pct']
                lines += [f"按案例配对重采样，P50 降幅的 95% 区间为 [{ci50[0]:.2f}%, {ci50[1]:.2f}%]，P95 为 [{ci95[0]:.2f}%, {ci95[1]:.2f}%]。",'']
                for k,tag in [('pilot4','先导四例'),('other96','其余 96 例')]:
                    v=c['subsets'][k]; reds=v['http_reduction_pct']
                    lines += [f"{tag}中，P50 和 P95 的降幅为 {reds['p50']:.2f}% 和 {reds['p95']:.2f}%，"
                              f"前后成功 {v['before']['successes']}、{v['after']['successes']} 例，完整轨迹一致 {v['matching_cases']['complete_semantic_trajectory_sha256']}/{v['n']} 例。",'']
            elif report['stage']=='pilot4':
                lines += ['四例结果用于筛选候选，百例质量及耗时需要单独实测。','']
        drift=method.get('historical_to_rerun') or method.get('pilot_control',{}).get('comparison')
        if drift:
            pct=drift['http_reduction_pct']
            lines+= [f"{m.upper()} 同一基线在历史记录及本次复测间的 P50/P95 降幅为 {pct['p50']:+.2f}%/{pct['p95']:+.2f}%。这两次测量可用来估计跨日期比较的波动量级。",'']
    if any('paired_arm_changes' in m for m in report['methods'].values()):
        lines+=['## 同四例消融对照','','同一行只切换一项配置。节省时间按正式请求的实测单步均值计算，各行的相对降幅分别使用该行起点为基准。','',
            '| 配置变化 | 单步总时延均值（前 → 后，毫秒） | 节省时间（毫秒） | 降幅 | 同输入配对请求数 | 完整轨迹一致 |',
            '|---|---:|---:|---:|---:|---:|']
        for m,method in report['methods'].items():
            for c in method.get('paired_arm_changes',[]):
                lines.append(f"| {m.upper()} {LABEL[c['before']]} → {LABEL[c['after']]} | {c['before_mean_ms']:.2f} → {c['after_mean_ms']:.2f} | "
                    f"{c['saved_mean_ms']:+.2f} | {c['reduction_pct']:+.2f}% | {c['matched_inputs']} | {c['matching_cases']['complete_semantic_trajectory_sha256']}/{n} |")
        lines.append('')
    lines+=['## 分阶段时延','',
        '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label,metric in table_rows():
        s=metric['stages']
        lines.append(f"| {label} | {s['tokens']:.4f} | {s['vision_ms']:.2f} | {s['language_prefill_ms']:.2f} | "
            f"{s['forwards_per_request']:.4f} × {s['decode_ms_per_forward']:.4f} ≈ {s['decode_ms']:.2f} | {s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    lines+=['','各阶段和单步总时延均以毫秒为单位，按正式请求取均值。Prefill、Decode 均含各自的输出层 Logits。Decode 单次均时由全部累计耗时除以实际前向次数。'
        '模型 Prefill 含视觉、语言和首个输出的 Logits。视觉缓存分支的计时包含特征拷贝、缺失图像编码与重组。'
        '未细分净差额为单步总时延扣除视觉编码、语言 Prefill 和 Decode 累计后的差额。','']
    lines.append('模型 Prefill 整段均值分别为 '+'，'.join(f"{label} {s['stages']['model_prefill_ms']:.2f} ms" for label,s in table_rows())+'。')
    cache_rows=[]
    for label,metric in table_rows():
        c=metric.get('cache_counts')
        if c:
            cache_rows.append(f"{label}处理了 {c['image_slots']} 个图像槽位，其中符合视觉缓存条件的槽位为 {c['eligible_queried_slots']} 个，"
                f"历史视觉特征命中 {c['historical_hit_slots']} 个。JPEG 解码和预处理分别命中 {c['jpeg_decoded_hits']}、{c['jpeg_prepared_hits']} 个槽位。")
    if cache_rows:
        lines+=['','## 图像缓存命中','',*cache_rows,'']
    if any(name in method['sources'] for method in report['methods'].values() for name in ('kernel','combined')):
        lines+=['','## 内核执行记录','',
            'Prefill 按实际投影调用计数，每个请求包含 144 个投影。短输入只对选择表指定的投影换用新分块。Decode 按正式请求的实际 CUDA Graph 重放次数计数。','',
            '| 配置 | 正式请求数 | 短 Prefill 命中请求数 | 原 Prefill 投影调用数 | 短 Prefill 优化投影调用数 | Decode 实际图重放次数 | 额外常驻 W4 权重（MiB） |',
            '|---|---:|---:|---:|---:|---:|---:|']
        references=[]
        coverage=[]
        for m,method in report['methods'].items():
            for name in ('kernel','combined'):
                if name not in method['sources']:
                    continue
                audits=[w['kernel_audit'] for w in method['sources'][name]['windows']]
                t=sum((Counter(a['observed_totals']) for a in audits),Counter())
                assert len({a['extra_resident_packed_bytes'] for a in audits})==1
                assert t['decode_graph_replays']==method['metrics'][name]['stages']['decode_forwards']
                lines.append(f"| {m.upper()} {LABEL[name]} | {t['formal_requests']} | {t['short_prefill_requests']} | {t['prefill_original_calls']} | "
                    f"{t['prefill_short_tuned_calls']} | {t['decode_graph_replays']} | {audits[0]['extra_resident_packed_mib']:.1f} |")
                references.append(f"[{m.upper()} {LABEL[name]}首个窗口安装回执](../{audits[0]['install']['path']})")
                bounds=audits[0]['short_prompt_range']
                coverage.append(f"{m.upper()} {LABEL[name]}的 {t['formal_requests']} 次请求中，"
                    f"{t['short_prefill_requests']} 次进入 {bounds[0]}–{bounds[1]} 行的短 Prefill 分支"
                    f"（{t['short_prefill_requests']/t['formal_requests']:.1%}），{t['prompt_ge2600_requests']} 次的输入至少 2600 行。")
        lines+=['','每个窗口均核对了 144 个投影的 W4 打包值和单行 FP16 输出逐位一致，Decode 的重放次数逐请求和阶段计时器对齐。'
            '额外常驻量只统计新布局中的权重，整卡峰值另见首表。逐请求回执的路径和 SHA-256 记录在 JSON 中。'+'、'.join(references)+'。']
        lines+=['',''.join(coverage)]
    lines+=['','## 实验条件','',
        'AWQ 和 GPTQ 各用自己的冻结 W4 权重，激活与视觉、KV 均为 FP16。使用进程内 UniExecutor、调度间隔 2、完整 Prefill 3072、session 4096、单卡单批、64 块 × 64 Token KV 和 Decode CUDA Graph。关闭前缀缓存和 Token 压缩。'
        '各案例冷启动图像缓存，保持原作者导航策略、temperature 0.3、top_p 0.95、seed 7、自然 EOS、最多 512 个生成 Token 和 400 步预算。','',
        '历史基线来自 11 月 26–27 日已经核验的十个十例窗口。跨日期的计时和显存对比可能受到整卡桌面占用、负载和时钟状态影响。'
        '本实验覆盖既有导航开发案例，每组每例以所列运行次数为准。与阶段计时、显存采样和逐案例对照相关的原始文件路径及哈希保存在配套 JSON 中。']
    return '\n'.join(lines)+'\n'


def local_run(value):
    candidate=Path(value)
    if not candidate.is_absolute():
        candidate=(ROOT/candidate) if (ROOT/candidate).is_dir() else RUN/candidate
    candidate=candidate.resolve()
    if not candidate.is_relative_to(RUN) or not (candidate/'protocol.json').is_file():
        raise ValueError(f'Expected a registered W4A16 run directory: {value}')
    return candidate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot4',action='store_true')
    mode.add_argument('--same100',action='store_true')
    mode.add_argument('--baseline-only',action='store_true',help='Verify and print full historical stage totals')
    parser.add_argument('--run',action='append',default=[],help='Run directory with all windows accepted for the requested methods; repeat for comparison arms')
    parser.add_argument('--control',action='append',default=[],help='Fresh four-case baseline for cross-date drift in --same100')
    parser.add_argument('--algorithms',nargs='+',choices=('awq','gptq'),default=['awq','gptq'])
    parser.add_argument('--output-stem',help='Optional new report basename')
    args=parser.parse_args()
    if args.baseline_only:
        base=read(BASE); audit=read(AUDIT)
        assert audit['status']=='passed' and audit['source_sha256']==sha(BASE)
        hist={a:aggregate(historical(base['groups'][a+'_w4a16'],set(base['roster'])),base['roster']) for a in args.algorithms}
        print(json.dumps(hist,ensure_ascii=False))
        return
    if not args.run:
        parser.error('Supply at least one completed --run (explicit source selection).')
    stage='same100' if args.same100 else 'pilot4'
    report=build(stage,args.algorithms,[local_run(p) for p in args.run],[local_run(p) for p in args.control])
    stem=args.output_stem or f'navigation_w4a16_latency_{stage}_20261205'
    assert Path(stem).name==stem and stem.startswith('navigation_w4a16_latency_') and '.' not in stem
    out=ROOT/'reports'/stem
    for ext,body in [('.json',json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'),('.md',markdown(report))]:
        path=out.with_suffix(ext)
        temp=path.with_suffix(ext+'.tmp')
        temp.write_text(body,encoding='utf-8')
        temp.replace(path)
    print(rel(out.with_suffix('.md')))


if __name__=='__main__':
    main()
