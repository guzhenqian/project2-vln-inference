"""Rebuild the frozen FP16+DART75 hundred-case comparison from raw paired windows."""
import argparse
import json
from pathlib import Path
from navigation_stage2_common import ROOT, write
import summarize_navigation_fp16_dart75_opt_20261207 as pilot
from summarize_navigation_fp16_dart75_opt_20261207 import (
    read, sha, source, POLICY_FIELDS, ENGINE, FP16_SHA, MEMORY_SCOPE, HEADER, checked_result,
    check_score, scan_case, rel, summarize, close, compare, dart_evidence,
    matched_selections, memory_window, acceleration_checks,
)
from navigation_w4a8_case_bootstrap_20261205 import paired_latency_ci

RUN=pilot.RUN/'same100_v1'
OUT=ROOT/'reports/navigation_fp16_dart75_same100_20261207'
ARMS=('baseline','combined')
NAMES={'baseline':'FP16＋DART 75% 原版','combined':'FP16＋DART 75% 优化版（4+4）'}


def audit_block(arm, roster, block, protocol):
    acceptance=RUN/f'chunk{block:02d}'/arm/'accepted.json'
    rec=read(acceptance)
    path=(ROOT/rec['source']).resolve()
    assert path.is_relative_to(acceptance.parent) and rec['protocol']==sha(RUN/'protocol.json')
    assert rec['amendment'] == sha(RUN/'audit_order_v2.json')
    arm_protocol=pilot.RUN/'pilot4'/arm/'arm_protocol.json'
    registered=read(arm_protocol)
    assert registered['sources']==protocol['arm_sources'][arm]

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
    assert sha(nav/'manifest.json') == raw['manifest_sha256'] and raw['case_count'] == len(roster['episodes'])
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
    assert next(locations, None) is None
    executed_order=list(cases)
    assert len(cases)==len(roster['episodes']) and {i:c['trajectory_id'] for i,c in cases.items()}==dict(zip(roster['episodes'],roster['trajectory_ids'],strict=True))
    cases={i:cases[i] for i in roster['episodes']}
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
    return dict(cases=cases, executed_order=executed_order, metrics=m, dart=dart, routes=source(route_path), arm_protocol=source(arm_protocol),
                acceleration=acceleration_checks(service,arm,cases), acceptance=source(acceptance),
                result=source(path), launch=source(service/'launch.json'),
                effective=source(service/'effective_inprocess_engine.json'), engine=cfg,
                weights_sha256=launch['model_weights_sha256'], sources_sha256=launch['sources_sha256'],
                memory=memory_window(nav,dict(raw, memory_scope=MEMORY_SCOPE, memory_sampling_target_ms=200)))



def build():
    protocol=read(RUN/'protocol.json')
    assert read(RUN/'status.json')['status']=='gpu_complete'
    assert protocol['runner']==source(ROOT/protocol['runner']['path'])
    assert protocol['roster']==source(pilot.ORIGINAL)
    assert protocol['selection']==source(pilot.RUN/'selection.json') and read(pilot.RUN/'selection.json')['winner']==ARMS[1]
    amendment=read(RUN/'audit_order_v2.json')
    assert amendment['protocol']==sha(RUN/'protocol.json') and amendment['runner']==source(ROOT/amendment['runner']['path'])
    full=read(pilot.ORIGINAL)
    ids=full['episodes']
    tracks=dict(zip(ids,full['trajectory_ids'],strict=True))
    reused=protocol['pilot_four']
    other=[i for i in ids if i not in reused]
    assert other==[i for block in protocol['new_windows'] for i in block] and len(other)==len(set(other))==96
    arms={}
    for arm in ARMS:
        windows=[]
        print('Auditing screened four',arm,flush=True)
        registered=pilot.fixed_cases()
        first=pilot.window(arm,registered)
        assert first['result']==protocol['proofs'][arm]['result'] and first['metrics']==protocol['proofs'][arm]['metrics']
        windows.append(first)
        for n,batch in enumerate(protocol['new_windows'],1):
            print('Auditing',arm,n,flush=True)
            manifest=dict(full,episodes=batch,trajectory_ids=[tracks[i] for i in batch])
            windows.append(audit_block(arm,manifest,n,protocol))
        cases={}
        for n,w in enumerate(windows):
            block=w.pop('cases')
            assert not (cases.keys() & block.keys())
            w['episodes']=list(block)
            for c in block.values():
                c.update(origin='reused4' if n==0 else f'new96/chunk{n:02d}',batch=w['result'])
            cases.update(block)
        assert len(cases)==100 and set(cases)==set(ids)
        cases={i:cases[i] for i in ids}
        arms[arm]=dict(cases=cases,metrics=summarize(cases),windows=windows,
                       peak_mib=max(w['memory']['peak_mib'] for w in windows),
                       other96_peak_mib=max(w['memory']['peak_mib'] for w in windows[1:]),
                       visual_before=sum(w['dart']['original_visual_tokens'] for w in windows),
                       visual_after=sum(w['dart']['retained_visual_tokens'] for w in windows))
        assert arms[arm]['visual_before']*3==arms[arm]['visual_after']*4
    for n in range(1,7):
        assert arms['baseline']['windows'][n]['executed_order']==arms['combined']['windows'][n]['executed_order']
    b,a=(arms[k]['cases'] for k in ARMS)
    subsets={}
    for name,keys in [('all100',ids),('screen4',reused),('other96',other)]:
        left,right=({i:x[i] for i in keys} for x in (b,a))
        result=compare(left,right)
        result.update(matched_selections(left,right))
        assert result['matched_inputs']==result['matched_requests']
        assert result['matching_cases']['initial_input_sha256']==len(keys)
        subsets[name]=result
    ci=paired_latency_ci(*({i:[r['http_s'] for r in x[i]['requests']] for i in ids} for x in (b,a)))
    for k in ('p50','p95'):
        close(ci[k]['reduction_pct'],subsets['all100']['http_reduction_pct'][k])
    recovered=RUN/'chunk01/baseline/attempt01/recovery.json'
    v=read(recovered)
    assert v['failure']==source(recovered.with_name('failure.json')) and v['amendment']==source(RUN/'audit_order_v2.json')
    old=read(ROOT/'reports/navigation_stage2_same100_20261109.json')
    hist=old['metrics']['dart75']
    assert [(str(e['episode_id']),str(e['trajectory_id'])) for e in hist['episodes']]==list(tracks.items())
    quality={str(e['episode_id']):dict(success=e['success'],spl=e['spl']) for e in hist['episodes']}
    old_summary=dict(report=source(ROOT/'reports/navigation_stage2_same100_20261109.json'),
        successes=hist['success_count'],spl=hist['spl'],p50=hist['request_median_s'],p95=hist['request_p95_s'],
        peak_mib=hist['sampled_whole_card_peak_mib'], cases=quality,
        same_success_as_new_baseline=sum(v['success']==b[i]['success'] for i,v in quality.items()),
        same_success_as_optimized=sum(v['success']==a[i]['success'] for i,v in quality.items()))
    return dict(status='complete',order_amendment=source(RUN/'audit_order_v2.json'),recovery=source(recovered),roster=protocol['roster'],protocol=source(RUN/'protocol.json'),selection=protocol['selection'],
                graph_reference=source(sorted((pilot.RUN/'fixed_graph_reference').glob('attempt*/result.json'))[-1]),
                summarizer=source(Path(__file__).resolve()),arms=arms,comparisons=subsets,case_bootstrap=ci,
                historic_eager_reference=old_summary)


def markdown(d):
    comp=d['comparisons']['all100']
    b,a=comp['before'],comp['after']
    reductions=comp['http_reduction_pct']
    other=d['comparisons']['other96']
    hist=d['historic_eager_reference']
    lines=['# FP16＋DART 75% 百例配对验证','',
           f"同一批 100 个开发案例，原版成功 {b['successes']}/100，优化版成功 {a['successes']}/100。"
           f"优化版单步延迟 P50、P95、均值分别降低 {reductions['p50']:.2f}%、{reductions['p95']:.2f}%、{reductions['mean']:.2f}%。",'',
           HEADER,'|---|---:|---:|---:|---:|---:|']
    for arm,x in d['arms'].items():
        m=x['metrics']
        lines.append(f"| {NAMES[arm]} | {m['sr']:.0%} | {m['spl']:.4f} | {m['http_s']['p50']:.3f} | {m['http_s']['p95']:.3f} | {x['peak_mib']:.0f} |")
    lines+=['','单步延迟合并全部有效导航模型请求的真实 HTTP 往返耗时。预热、收尾和沿用动作队列的步骤排除。显存为评测器存活期间每 200 毫秒的整卡采样峰值，包含两次评测器预热，各窗口原始采样保存在 JSON。','',
            '## 筛选四例与其余 96 例','',
            '| 案例范围 | 成功数（原版 → 优化版） | 有效请求数（原版 → 优化版） | P50 降幅 | P95 降幅 |','|---|---:|---:|---:|---:|']
    for name,label in [('screen4','筛选时已跑的四例'),('other96','未参与筛选的 96 例'),('all100','全部百例')]:
        c=d['comparisons'][name]
        lines.append(f"| {label} | {c['before']['successes']} → {c['after']['successes']} | {c['before']['requests']} → {c['after']['requests']} | {c['http_reduction_pct']['p50']:.2f}% | {c['http_reduction_pct']['p95']:.2f}% |")
    lines+=['',f"完整百例的两组峰值均出现在复用的四例。单看新增 96 例，峰值显存为 {d['arms']['baseline']['other96_peak_mib']:.0f} → {d['arms']['combined']['other96_peak_mib']:.0f} MiB。",'',
            '## 阶段时延','',
            '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm,x in d['arms'].items():
        s=x['metrics']['stages']
        lines.append(f"| {NAMES[arm]} | {s['tokens']:.4f} | {s['vision_ms']:.2f} | {s['language_prefill_ms']:.2f} | {s['forwards_per_request']:.4f} × {s['decode_ms_per_forward']:.4f} ≈ {s['decode_ms']:.2f} | {s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    lines+=['','阶段时延单位为毫秒，按请求取均值。Prefill、Decode 均含各自的输出层 Logits。语言 Prefill 是模型 Prefill 的子项，每次实际 Decode 前向均纳入累计。未细分净差额为单步总时延扣减视觉、语言 Prefill 和 Decode 后的差值。','',
            f"模型 Prefill 整段均值为 {b['stages']['model_prefill_ms']:.2f} → {a['stages']['model_prefill_ms']:.2f} 毫秒。实际 Decode 前向总数为 {b['stages']['decode_forwards']} → {a['stages']['decode_forwards']}。",'',
            '## 一致性与长尾','',
            f"- 同一步且输入相同的 {comp['matched_inputs']} 对请求中，{comp['identical_selection_positions']} 对 DART 保留位置完全一致，{comp['same_output_among_matched']} 对输出文本相同。完整输出、动作序列、语义轨迹分别有 {comp['matching_cases']['model_outputs_sha256']}、{comp['matching_cases']['action_sequence_sha256']}、{comp['matching_cases']['complete_semantic_trajectory_sha256']} 例一致。",
            f"- 成功转失败 {len(comp['successes_lost'])} 例（{'、'.join(comp['successes_lost']) or '无'}），失败转成功 {len(comp['successes_gained'])} 例（{'、'.join(comp['successes_gained']) or '无'}）。请求或格式错误 {b['errors']} → {a['errors']}。",
            f"- 单步延迟 P99 由 {b['http_s']['p99']:.3f} 秒变为 {a['http_s']['p99']:.3f} 秒，最慢请求由 {b['http_s']['maximum']:.3f} 秒变为 {a['http_s']['maximum']:.3f} 秒。{100-len(comp['non_improving_case_ids'])}/100 例自身的 P50 下降。"]
    ci=d['case_bootstrap']
    lines += [f"- 按匹配案例成对重采样 {ci['draws']} 次，P50 降幅的 95% 区间为 {ci['p50']['ci95_pct'][0]:.2f}%～{ci['p50']['ci95_pct'][1]:.2f}%，P95 为 {ci['p95']['ci95_pct'][0]:.2f}%～{ci['p95']['ci95_pct'][1]:.2f}%。区间仅描述本开发名单及本次实测的波动。",'',
              '## 方案、基准与证据','',
              '原版以 CPU 选择 DART 视觉 Token，优化版用 GPU 分批处理同尺寸图像的评分与稳定排序，并在每个案例内复用历史图像特征、JPEG 解码及预处理结果。两组均使用相同 FP16 权重，四个图像枢轴与四个共享文本枢轴，每图固定 300→225，保留全部非视觉位置；前两层全长，后续层使用裁剪后的序列和紧凑 KV。候选在四例筛选结束时冻结。','',
              '两组使用进程内 UniExecutor、调度间隔 2、完整 Prefill 3072、会话长度 4096、batch/TP/DP 均为 1，FP16 KV 采用 64 块 × 64 Token；使用 Decode CUDA Graph，关闭前缀缓存。沿用自然 EOS、temperature 0.3、top_p 0.95、max_tokens 512、seed 7、每例最多 400 步，保持策略、图像历史与动作解析。原版与优化版分别复用同一组四例，另各补跑六批互不重叠的 16 例，两组运行先后顺序逐批交替。','',
              '首批原版 16 例完成后，汇总校验发现模拟器执行顺序与清单不同。按实际执行顺序对齐逐请求计时，用案例号和轨迹号核对名单后复用了这批原始记录。各配对批次均已核实两组实际执行顺序一致。','',
              f"截图中的历史 eager 百例为 {hist['successes']}/100 成功、SPL {hist['spl']:.4f}，P50/P95 为 {hist['p50']:.3f}/{hist['p95']:.3f} 秒。当前提速统一相对于新系统同期 CPU 选择器原版计算。完整逐例轨迹摘要、逐请求计时、失败案例、源文件哈希与显存窗口见同名 JSON。"]
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    result=build()
    write(OUT.with_suffix('.json'),result,exclusive=False)
    OUT.with_suffix('.md').write_text(markdown(result),encoding='utf8')
    print('COMPLETE',rel(OUT.with_suffix('.md')),flush=True)
