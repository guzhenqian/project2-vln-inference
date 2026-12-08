"""Reconstruct the registered same100 W4A4 comparison, including the 96-case complement."""
import argparse
from pathlib import Path
import time

from audit_w4a16_visual_wide_20261205 import audit_wide_cache
from navigation_w4a16_visual_miss_20261205 import audit_visual_miss
from run_navigation_w4a16_latency_next_20261205 import audit_fast_pixels
from run_navigation_w4a4_selected_same100_20261206 import (
    BASE, MODELS, PACKED, PILOT_REPORT, ROOT, ROSTER, RUN, digest, pilot, read, register, save,
)
from summarize_navigation_w4a4_pilot_20261206 import audit_kernel
from summarize_w4a16_latency_20261205 import historical, scan_case
from summarize_w4a8_winner100_20261205 import (
    POLICY_FIELDS, checked_result, close, compare, memory_window, rel, source, summarize,
)

OUTPUT = ROOT/'reports/navigation_w4a4_selected_same100_20261206'
MEMORY_SCOPE = 'Entire evaluator lifetime including setup and two evaluator warmups; service startup, separate shape smokes and tail flush excluded'


def verify_score(case, observed, manifest):
    assert case['trajectory_id']==str(observed['trajectory_id'])
    assert case['steps']==observed['steps'] and case['stop_source']==observed['terminal_stop_source']
    distance = observed['metrics']['distance_to_goal']
    success = int(case['terminal_action']=='STOP' and case['stop_source']=='model'
                  and not case['terminal_error'] and distance<manifest['success_distance_m'])
    assert success==case['success']
    close(success*observed['start_distance_m']/max(observed['path_length_m'],observed['start_distance_m']),case['spl'])
    case.update(final_distance_m=distance,start_distance_m=observed['start_distance_m'],
                path_length_m=observed['path_length_m'],time_limit_reached=observed['time_limit_reached'])


def candidate_window(model, expected, acceptance, protocol, origin):
    rec = read(acceptance)
    path = (ROOT/rec['source']).resolve()
    assert path.is_relative_to(acceptance.parent.resolve())
    if origin=='new96':
        assert rec['protocol_sha256']==digest(RUN/'protocol.json') and rec['episode_ids']==expected
    else:
        assert rec['protocol_sha256']==digest(acceptance.parent/'protocol.json')
    raw = checked_result(path,rec['sha256'])
    cfg = protocol['models'][model]
    assert raw['group']==cfg['group'] and raw['arm']=='combined' and raw['model_weights_sha256']==cfg['weights']
    assert raw['case_count']==len(expected) and not raw['infrastructure_errors'] and not raw['warmup_errors']
    nav, service = path.parent/'navigation', path.parent/'service'
    launch,effective,_ = pilot.system.execution_gate(service,pilot.legacy_binding(cfg['group']),cfg['sources'])
    assert raw['source_sha256']==cfg['sources'] and launch['extra_sources_sha256']==cfg['extra_sources']
    for name,value in (cfg['sources']|cfg['extra_sources']).items():
        assert digest(service/'source_snapshot'/name)==value, name
    manifest = read(nav/'manifest.json')
    full = read(ROSTER)
    ids = dict(zip(full['episodes'],full['trajectory_ids'],strict=True))
    assert list(manifest['episodes'])==expected and manifest['trajectory_ids']==[ids[e] for e in expected]
    assert all(full[k]==manifest[k] for k in POLICY_FIELDS) and digest(nav/'manifest.json')==raw['manifest_sha256']
    assert len(read(nav/'warmups.json'))==2 and raw['timing_navigation_first_actual_request']==4 and raw['timing_start']==2
    timings = iter((service/f'timing_{i:03d}.json',i,None) for i in range(4,raw['timing_end_exclusive']))
    cases = {}
    for result,obs in zip(raw['episodes'],read(nav/'summary.json')['episodes'],strict=True):
        eid = result['episode_id']
        assert eid==str(obs['episode_id']) and eid not in cases and result['trajectory_id']==ids[eid]
        steps = nav/f'episode_{eid}/steps.jsonl'
        case = scan_case(result,steps,timings,raw['trajectory_evidence'][eid],raw['step_files_sha256'][rel(steps)])
        verify_score(case,obs,manifest)
        case.update(origin=origin, batch_source=rel(path))
        cases[eid]=case
    assert set(cases)==set(expected) and next(timings,None) is None
    metrics = summarize(cases)
    assert metrics['requests']==raw['actual_model_calls'] and metrics['errors']==raw['error_count']
    assert metrics['stages']['decode_forwards']==raw['stage_summary']['actual_decode_forwards']
    close(metrics['http_s']['p50'],raw['request_median_s'])
    close(metrics['http_s']['p95'],raw['request_p95_s'])
    close(metrics['http_s']['mean']*metrics['requests'],raw['request_total_s'])
    close(metrics['spl'],raw['spl'])
    memory = memory_window(nav,dict(raw,memory_sampling_target_ms=200,memory_scope=MEMORY_SCOPE))
    kernel = audit_kernel(service,cases,PACKED)
    assert kernel['weight_cache_mib']==1759.5703125 and kernel['layout_module_counts']=={'packed_mma':144}
    vision = audit_wide_cache(path.parent,raw)
    assert vision['numerical_gate_passed'] and vision['strict_bitwise_feature_gate']
    assert set(expected)=={str(r['episode_id']) for r in vision['case_cache_reset_receipts']}
    misses = audit_visual_miss(path.parent,raw)
    pixels = audit_fast_pixels(path.parent,raw)
    audit = dict(origin=origin, case_ids=expected, execution_order=list(cases), metrics=metrics,
        acceptance=source(acceptance), result=source(path), manifest=source(nav/'manifest.json'), memory=memory,
        model_weights_sha256=raw['model_weights_sha256'], original_recipe=launch['recipe'],
        launch=source(service/'launch.json'), effective=source(service/'effective_inprocess_engine.json'),
        engine=effective['effective_engine_config'], request_index_first=4, request_index_end_exclusive=raw['timing_end_exclusive'],
        kernel=kernel, image_cache_resets=vision['case_cache_reset_receipts'], image_numerical_gates=vision['numerical_sources'],
        tiered_copy_gate=source(service/'vision_tiered_copy_gate_0001.json'), hot_cache_peak_mib=vision['formal_logical_gpu_cache_peak_mib'],
        vision_uploads=misses['totals'], jpeg_packing_receipts=pixels['formal_request_receipts'],
        image_feature_receipts=[{'source':r['source'],'sha256':r['sha256']} for r in vision['formal_request_receipts']],
        jpeg_receipts=vision['jpeg_inputs'])
    return cases,audit


def original_arm(group,roster):
    original = historical(group,set(roster['episodes']))
    for window in original['windows']:
        path = ROOT/window['result']['path']
        raw = checked_result(path,window['result']['sha256'])
        folder = path.parent/'navigation'
        manifest = read(folder/'manifest.json')
        assert len(read(folder/'warmups.json'))==2 and all(roster[k]==manifest[k] for k in POLICY_FIELDS)
        summary = read(folder/'summary.json')
        assert len(summary['episodes'])==raw['case_count']==len(manifest['episodes'])
        assert raw['timing_navigation_first_actual_request']==4 and raw['timing_start']==2
        index = 4
        for ep in summary['episodes']:
            case = original['cases'][str(ep['episode_id'])]
            verify_score(case,ep,manifest)
            case.update(origin='unified_new_system_baseline', batch_source=rel(path))
            for r in case['requests']:
                assert r['timing_index']==index and Path(r['timing_source']).parent==(path.parent/'service').relative_to(ROOT)
                index+=1
        assert index==raw['timing_end_exclusive']
        m = window['memory']
        normalized = memory_window(folder,dict(raw,gpu_samples_sha256=m['sha256'],memory_sampling_target_ms=200,memory_scope=MEMORY_SCOPE))
        assert normalized['samples']==m['sample_count'] and normalized['peak_mib']==m['peak_mib']
    original['cases']={eid:original['cases'][eid] for eid in roster['episodes']}
    original['metrics']=summarize(original['cases'])
    original['peak_mib']=max(w['memory']['peak_mib'] for w in original['windows'])
    assert original['peak_mib']==group['sampled_whole_card_peak_mib']
    return original


def build():
    chunks,protocol = register()
    assert protocol==read(RUN/'protocol.json') and read(RUN/'status.json')['status']=='gpu_complete'
    full = read(ROSTER)
    historical_report = read(BASE)
    four_report = read(PILOT_REPORT)
    arms,comparisons = {},{}
    for model in MODELS:
        print('AUDIT originals',model,flush=True)
        before = original_arm(historical_report['groups'][model+'_w4a4'],full)
        windows = [(protocol['reused'],ROOT/protocol['models'][model]['pilot_acceptance']['path'],'pilot4')]
        windows.extend((m['episodes'],RUN/model/f'chunk{i:02d}/accepted.json','new96') for i,m in enumerate(chunks,1))
        candidates, audits = {}, []
        for expected,acceptance,origin in windows:
            print('AUDIT',model,origin,acceptance.parent.name,flush=True)
            cases,audit = candidate_window(model,expected,acceptance,protocol,origin)
            assert not (cases.keys() & candidates.keys())
            if origin=='pilot4':
                previous = four_report['measurements'][model]['packed']
                assert audit['metrics']==previous['metrics']
                assert audit['memory']['peak_mib']==previous['audit']['memory']['peak_mib']
            candidates.update(cases)
            audits.append(audit)
        assert set(candidates)==set(full['episodes'])
        candidates = {e:candidates[e] for e in full['episodes']}
        after = dict(cases=candidates,windows=audits,metrics=summarize(candidates),
                     peak_mib=max(a['memory']['peak_mib'] for a in audits))
        arms[model] = dict(before=before,after=after)
        all100 = compare(before['cases'],candidates)
        parts = {}
        for name,ids in [('reused4',protocol['reused']),('new96',protocol['new'])]:
            parts[name]=compare({i:before['cases'][i] for i in ids},{i:candidates[i] for i in ids})
        assert sum(parts[k]['matched_requests'] for k in parts)==all100['matched_requests']
        comparisons[model]=dict(all100=all100,**parts, peak_delta_mib=after['peak_mib']-before['peak_mib'],
            pilot_contemporaneous=four_report['comparisons'][model]['packed'])
    return dict(status='complete',roster=full,protocol=source(RUN/'protocol.json'),sources=dict(
        pilot=source(PILOT_REPORT),baseline=source(BASE),summary_code=source(Path(__file__).resolve()),
        selected_kernel=source(PACKED)), counts=protocol['counts'], reused_ids=protocol['reused'], new_ids=protocol['new'],
        arms=arms, comparisons=comparisons,
        definitions=dict(latency='All valid model-called HTTP requests pooled before percentiles. Warmups, flush and non-model actions excluded.',
                         peak_memory=MEMORY_SCOPE, peak_interval_ms=200, phases='First-token logits in language/model prefill; each real decode forward includes its logits.',
                         scope='The pre-existing 100 development episodes; four used for screening, 96 outside navigation pilot. Historical baseline uses the same new system.'))


def markdown(r):
    labels={'before':'优化前','after':'优化后'}
    lines=['# W4A4 百例导航验证','',
           'AWQ 和 GPTQ 分别在同一批固定的 100 条开发案例上比较优化前后。每组优化后复用 4 条已用冻结方案完成的导航，新增其余 96 条。优化前采用统一新系统下已完成的同权重百例。','']
    for model,c in r['comparisons'].items():
        a,b=c['all100']['before'],c['all100']['after']
        d=c['all100']['http_reduction_pct']
        lines.append(f"- **{model.upper()} W4A4** 的单步延迟 P50 降低 {d['p50']:.2f}%，P95 降低 {d['p95']:.2f}%，均值降低 {d['mean']:.2f}%。成功数由 {a['successes']}/100 到 {b['successes']}/100，峰值显存变化 {c['peak_delta_mib']:+.0f} MiB。")
    lines+=['','## 导航实测','',
        '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
        '|---|---:|---:|---:|---:|---:|']
    for model,arms in r['arms'].items():
        for role,arm in arms.items():
            m,p=arm['metrics'],arm['metrics']['http_s']
            lines.append(f"| {model.upper()} W4A4 {labels[role]} | {m['sr']:.0%} | {m['spl']:.4f} | {p['p50']:.3f} | {p['p95']:.3f} | {arm['peak_mib']:.0f} |")
    lines+=['','单步延迟按所有真实模型请求的 HTTP 往返时间合并计算，各窗口的预热、收尾以及沿用已解析动作的步骤均排除。峰值显存取每 200 毫秒整卡采样的最大值。原版每组有 5 个 20 例窗口，优化版每组有 1 个 4 例和 6 个 16 例窗口。显存窗口从评测器启动到退出，含评测器的两次预热。各次峰值与原始采样均保存在 JSON。','',
        '## 四例筛选结果与其余 96 例','',
        '| 配置 | 案例 | 成功数（前 → 后） | SPL（前 → 后） | 单步延迟 P50（秒，前 → 后） | P50 降幅 | 单步延迟 P95（秒，前 → 后） | P95 降幅 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for model,c in r['comparisons'].items():
        for key,title in [('pilot_contemporaneous','筛选四例'),('new96','新增 96 例')]:
            pairing=c[key]
            a,b=pairing['before'],pairing['after']
            d=pairing['http_reduction_pct']
            lines.append(f"| {model.upper()} W4A4 | {title} | {a['successes']} → {b['successes']} | {a['spl']:.4f} → {b['spl']:.4f} | {a['http_s']['p50']:.3f} → {b['http_s']['p50']:.3f} | {d['p50']:.2f}% | {a['http_s']['p95']:.3f} → {b['http_s']['p95']:.3f} | {d['p95']:.2f}% |")
    lines+=['','筛选四例使用当时同期开跑的原版与胜出方案。96 例和百例总表以 12 月 1 日同系统原版为基线。百例总表中的四例原版也取自同一份百例基线。固定百例来自既有开发集，新增 96 例均未参与本轮四例导航筛选。','',
        '## 阶段时延','',
        '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for model,arms in r['arms'].items():
        for role,arm in arms.items():
            s=arm['metrics']['stages']
            lines.append(f"| {model.upper()} W4A4 {labels[role]} | {s['tokens']:.4f} | {s['vision_ms']:.2f} | {s['language_prefill_ms']:.2f} | {s['forwards_per_request']:.4f} × {s['decode_ms_per_forward']:.4f} ≈ {s['decode_ms']:.2f} | {s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    lines+=['','阶段耗时均为毫秒。Prefill、Decode 均含各自的输出层 Logits。Decode 次数取实际前向次数，单次均时为累计 Decode 时长除以实际前向总数。未细分净差额为 HTTP 单步总时延减去视觉编码、语言 Prefill 和 Decode 累计。模型 Prefill 含视觉、语言、首个输出层及模型调用范围内的其他耗时，作为包含关系单列如下。','',
        '| 配置 | 成功数／案例数 | 有效请求数 | 模型 Prefill（毫秒） | 实际 Decode 前向总数 | 请求或格式错误数 |',
        '|---|---:|---:|---:|---:|---:|']
    for model,arms in r['arms'].items():
        for role,arm in arms.items():
            m=arm['metrics']
            lines.append(f"| {model.upper()} W4A4 {labels[role]} | {m['successes']}/{m['n']} | {m['requests']} | {m['stages']['model_prefill_ms']:.2f} | {m['stages']['decode_forwards']} | {m['errors']} |")
    lines+=['','## 轨迹、失败样本与长尾','']
    for model,c in r['comparisons'].items():
        x=c['all100']
        m=x['matching_cases']
        pa,pb=x['before']['http_s'],x['after']['http_s']
        lines += [f"- **{model.upper()}** 在 {m['model_outputs_sha256']}/100 例中逐步输出完全相同，{m['action_sequence_sha256']}/100 例动作序列相同，{m['complete_semantic_trajectory_sha256']}/100 例完整语义轨迹相同。同一步且同一输入有 {x['matched_requests']} 次，其中 {x['same_output_among_matched']} 次输出相同。由成功变为失败的案例为 {', '.join(x['successes_lost']) or '无'}，由失败变为成功的案例为 {', '.join(x['successes_gained']) or '无'}。",
                  f"- {model.upper()} 的 P99 为 {pa['p99']:.3f} → {pb['p99']:.3f} 秒，最长请求为 {pa['maximum']:.3f} → {pb['maximum']:.3f} 秒。{100-len(x['non_improving_case_ids'])}/100 个案例的单步延迟 P50 下降。优化后仍失败的案例为 {', '.join(x['after']['failed_case_ids']) or '无'}。"]
    lines+=['','## 比较边界与复核','',
        '优化前后使用相同 RTX 4070 Ti、检查点和 W4A4 数值规则。原版在矩阵乘前将四位值拓宽。优化版在 144 个语言投影中共享重排后的打包 W4 权重，Prefill 使用原生 INT4 MMA，单 Token Decode 使用 DP4A，并按案例复用历史图像特征和 JPEG 预处理结果。保留原权重，额外的权重缓存为 1759.57 MiB。实测峰值还包含整卡的其他分配，表内耗时降幅覆盖整套方案。','',
        '统一使用进程内 UniExecutor、调度间隔 2、完整 Prefill 上限 3072、会话长度 4096、batch/TP/DP 均为 1、64 个 64 Token 的 KV 块及 Decode CUDA Graph。视觉和 KV 为 FP16，保留全部输入，关闭前缀缓存。沿用作者导航策略、图像历史、动作解析及自然 EOS。temperature 为 0.3，top_p 为 0.95，生成上限 512，seed 为 7，每例最多 400 步。','',
        '每个有效请求的计时来源、逐例配对、全部失败案例及各窗口采样记录见同名 JSON。百例原版来自 12 月 1 日的同系统记录，跨日期的驱动负载和桌面显存占用可能影响尾部与峰值。']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-gpu',action='store_true')
    args=parser.parse_args()
    if args.after_gpu:
        while True:
            status=read(RUN/'status.json')['status']
            if status=='gpu_complete':
                break
            if status=='interrupted':
                raise RuntimeError('Navigation controller interrupted; resume it before the final audit')
            time.sleep(30)
    result=build()
    save(OUTPUT.with_suffix('.json'),result)
    report=OUTPUT.with_suffix('.md')
    tmp=report.with_suffix('.md.tmp')
    tmp.write_text(markdown(result),encoding='utf-8')
    tmp.replace(report)
    print('COMPLETE',rel(report),flush=True)


if __name__=='__main__':
    main()
