"""Reconstruct W4A4 same-four results and check per-request kernel and visual receipts."""
import argparse
from collections import Counter
from pathlib import Path

from navigation_stage2_common import ROOT, digest, read
from probe_navigation_w4a4_packed_20261206 import PACKED
from run_navigation_w4a4_pilot_20261206 import roster
from run_navigation_w4a8_vision_baseline_20261204 import save
from run_navigation_precision_newsystem_20261201 import execution_gate
from serve_navigation_w4a4_pilot_20261206 import RUN, SELECTION, legacy_binding
from summarize_w4a16_latency_20261205 import scan_case
from summarize_w4a8_winner100_20261205 import (
    POLICY_FIELDS, checked_result, close, compare, memory_window, rel, source, summarize,
)


OUTPUT=ROOT/'reports/navigation_w4a4_pilot_20261206'
ARMS=('baseline','vision','kernel','combined')
LABEL={'baseline':'优化前','vision':'仅优化图像处理','kernel':'仅优化 W4A4 内核',
       'combined':'内核与图像处理同时优化','packed':'共享打包权重与图像优化'}


def audit_kernel(service,cases,selection):
    install=read(service/'w4a4_kernel_install.json')
    assert install['selection_sha256']==digest(selection) and install['projected_modules']==144
    table=read(selection)
    assert all(digest(service/'w4a4_native_sources'/Path(name).name)==value for name,value in table['native_files'].items())
    assert install['warmup_baseline_verified'] and all(c['exact_fp16_bits'] for g in install['loaded_projection_gates'] for c in g['checks'])
    counts=Counter()
    paths=[]
    for case in cases.values():
        for req in case['requests']:
            path=service/f"w4a4_kernel_request_{req['timing_index']:04d}.json"
            entry=read(path)
            assert entry['prefill_rows']==req['prompt_tokens'] and entry['actual_decode_forwards']==req['decode_forwards']
            assert entry['cache_keys_unchanged'] and entry['prefill_executed_modules']==144
            pre,dec=entry['prefill_modules_by_route'],entry['captured_decode_modules_by_route']
            assert sum(pre.values())==sum(dec.values())==144
            for name,num in pre.items():
                counts[name+'_prefill_projections']+=num
            for name,num in dec.items():
                counts[name+'_decode_projections']+=num*req['decode_forwards']
            paths.append(source(path))
    assert counts['expanded_nk_prefill_projections']+counts['packed_mma_prefill_projections']>0
    result=dict(weight_cache_mib=install['additional_weight_bytes']/2**20,counts=dict(counts),
                cache_bytes_by_layout=install['cache_bytes_by_layout'],layout_module_counts=install['layout_module_counts'],
                install=source(service/'w4a4_kernel_install.json'),request_receipts=paths)
    if selection==PACKED:
        capture=read(service/'w4a4_packed_capture.json')
        assert capture['selection_sha256']==digest(PACKED) and capture['original_selection_sha256']==digest(SELECTION)
        forwards=sum(r['decode_forwards'] for c in cases.values() for r in c['requests'])
        assert counts['packed_mma_decode_projections']==capture['packed_dp4a_capture_modules']*forwards
        result['packed_decode_capture']=dict(**source(service/'w4a4_packed_capture.json'),receipt=capture)
    return result


def window(arm,model):
    packed=arm=='packed'
    service_arm='combined' if packed else arm
    directory=RUN/f"{service_arm}_{model}_v{2 if packed else 1}"
    record=read(directory/'accepted.json')
    prot=read(directory/'protocol.json')
    assert digest(directory/'protocol.json')==record['protocol_sha256']
    case_list=roster()
    assert prot['manifest']==case_list and prot['group']==model+'_w4a4' and prot['arm']==service_arm
    path=(ROOT/record['source']).resolve()
    assert path.is_relative_to(directory)
    raw=checked_result(path,record['sha256'])
    service,nav=path.parent/'service',path.parent/'navigation'
    launch,effective,_=execution_gate(service,legacy_binding(prot['group']),prot['sources'])
    assert launch['variant']==service_arm and launch['model_weights_sha256']==raw['model_weights_sha256']==prot['weights']
    assert launch['extra_sources_sha256']==prot['extra_sources']
    for s,v in (prot['sources']|prot['extra_sources']).items():
        assert digest(service/'source_snapshot'/s)==v
    manifest=read(nav/'manifest.json')
    assert all(manifest[k]==case_list[k] for k in (*POLICY_FIELDS,'episodes','trajectory_ids'))
    assert digest(nav/'manifest.json')==raw['manifest_sha256'] and not raw['infrastructure_errors'] and not raw['warmup_errors']
    assert raw['timing_start']==2 and raw['timing_navigation_first_actual_request']==4
    timing=iter((service/f'timing_{i:03d}.json',i,None) for i in range(4,raw['timing_end_exclusive']))
    cases={}
    for ep,observed in zip(raw['episodes'],read(nav/'summary.json')['episodes'],strict=True):
        eid=str(ep['episode_id'])
        assert eid==str(observed['episode_id'])
        steps=nav/f'episode_{eid}/steps.jsonl'
        case=scan_case(ep,steps,timing,raw['trajectory_evidence'][eid],raw['step_files_sha256'][rel(steps)])
        success=int(case['terminal_action']=='STOP' and observed['terminal_stop_source']=='model' and
                    not case['terminal_error'] and observed['metrics']['distance_to_goal']<case_list['success_distance_m'])
        assert success==case['success']
        close(case['spl'],success*observed['start_distance_m']/max(observed['start_distance_m'],observed['path_length_m']))
        cases[eid]=case
    assert list(cases)==case_list['episodes'] and next(timing,None) is None
    metrics=summarize(cases)
    assert metrics['requests']==raw['actual_model_calls'] and metrics['errors']==raw['error_count']
    close(metrics['http_s']['p50'],raw['request_median_s'])
    close(metrics['http_s']['p95'],raw['request_p95_s'])
    close(metrics['http_s']['mean']*metrics['requests'],raw['request_total_s'])
    close(metrics['spl'],raw['spl'])
    memory=memory_window(nav,dict(raw,memory_sampling_target_ms=200,
                      memory_scope='Entire evaluator lifetime including two evaluator warmups; service startup and tail excluded'))
    audit=dict(protocol=source(directory/'protocol.json'),result=source(path),accepted=source(directory/'accepted.json'),
               original_recipe=launch['recipe'],engine=effective['effective_engine_config'],source_weights=prot['weights'],
               navigation_manifest=source(nav/'manifest.json'),memory=memory)
    audit['effective_quantization']=dict(weight_values_bits=4,activation_values_bits=4,
        activation_group='per token per 128 input channels',native_int4_prefill_observed=False,
        original_packed_weights_retained=True,additional_weight_cache_mib=0,
        prefill_routes=['original packed A4/W4 widened to signed bytes for INT8 MMA'],
        decode_routes=['original balanced W4A4'])
    if service_arm in ('vision','combined'):
        from audit_w4a16_visual_wide_20261205 import audit_wide_cache
        from navigation_w4a16_visual_miss_20261205 import audit_visual_miss
        from run_navigation_w4a16_latency_next_20261205 import audit_fast_pixels
        vision=audit_wide_cache(path.parent,raw)
        assert vision['numerical_gate_passed'] and len(vision['case_cache_reset_receipts'])==4
        misses=audit_visual_miss(path.parent,raw)
        pixels=audit_fast_pixels(path.parent,raw)
        audit['vision']=dict(case_resets=vision['case_cache_reset_receipts'],numerical_gate=vision['numerical_sources'],
                             visual_uploads=misses['totals'],input_pixels=pixels)
    if service_arm in ('kernel','combined'):
        audit['kernel']=audit_kernel(service,cases,PACKED if packed else SELECTION)
        counts=audit['kernel']['counts']
        audit['effective_quantization'].update(
            native_int4_prefill_observed=bool(counts.get('packed_mma_prefill_projections',0)),
            additional_weight_cache_mib=audit['kernel']['weight_cache_mib'],
            prefill_routes=[key for key,value in counts.items() if key.endswith('_prefill_projections') and value],
            decode_routes=[key for key,value in counts.items() if key.endswith('_decode_projections') and value],
            frozen_table=source(PACKED if packed else SELECTION))
    return dict(cases=cases,metrics=metrics,audit=audit)


def build():
    measurements={model:{arm:window(arm,model) for arm in ARMS} for model in ('awq','gptq')}
    packed_screen=read(PACKED)
    assert packed_screen['original_selection_sha256']==digest(SELECTION)
    for model,arms in measurements.items():
        if packed_screen['comparison'][model+'_w4a4']['selected_packed_shapes']:
            arms['packed']=window('packed',model)
    history_path=ROOT/'reports/navigation_precision_newsystem_same100_20261201.json'
    historical=read(history_path)
    reproduced={}
    comparisons={}
    for model,arms in measurements.items():
        base=arms['baseline']
        previous=historical['groups'][model+'_w4a4']
        assert previous['model_weights_sha256']==base['audit']['source_weights']
        prior={c['episode_id']:c for c in previous['cases']}
        reproduced[model]={}
        for eid,c in base['cases'].items():
            earlier=prior[eid]
            assert earlier['trajectory_id']==c['trajectory_id']
            reproduced[model][eid]=dict(previous_success=earlier['success'],current_success=c['success'],
                action_match=earlier['trajectory']['action_sequence_sha256']==c['traces']['action_sequence_sha256'],
                trajectory_match=earlier['trajectory']['complete_semantic_trajectory_sha256']==c['traces']['complete_semantic_trajectory_sha256'])
        comparisons[model]={arm:compare(arms['baseline']['cases'],data['cases']) for arm,data in arms.items() if arm!='baseline'}
        comparisons[model]['kernel_to_combined']=compare(arms['kernel']['cases'],arms['combined']['cases'])
        comparisons[model]['vision_to_combined']=compare(arms['vision']['cases'],arms['combined']['cases'])
        if 'packed' in arms:
            comparisons[model]['combined_to_packed']=compare(arms['combined']['cases'],arms['packed']['cases'])
    select=read(SELECTION)
    screens={}
    for model,table in select['models'].items():
        measured=[]
        for entry in table['shapes']:
            raw=SELECTION.parent/f"{model}_{entry['label']}_{entry['m']}.json"
            item=read(raw)
            assert all(item[k]==entry[k] for k in entry)
            options=item['layout_winners']
            measured.append(dict(shape=entry,source=source(raw),eligible_options={
                layout:dict(choice=key,ms=item['median_ms'][key]) for layout,key in options.items()},
                bit_exact_trials=sum(v['different_fp16_bits']==0 for v in item['numerical_checks'].values()),
                numeric_trials=len(item['numerical_checks'])))
        screens[model]=measured
    return dict(scope='Only four fixed development episodes; same four per arm',roster=roster(),
                measurements=measurements,comparisons=comparisons,
                historical_four_case_identity=dict(source=source(history_path),comparisons=reproduced,
                    latency_pool='All latency observations in this report come from the fresh four-case runs'),
                offline_screen=dict(selection=source(SELECTION),protocol=source(SELECTION.parent/'protocol.json'),
                    native_files=select['native_files'],observed_native_instructions=select['native_sass_ops'],models=screens),
                shared_packed_screen=dict(selection=source(PACKED),comparison=packed_screen['comparison'],
                    evidence=[source(p) for p in sorted(PACKED.parent.glob('*_w4a4_*.json'))]),
                interrupted_attempts=[dict(**source(p),error=read(p)['error']) for p in sorted(RUN.glob('*/attempt*/failure.json'))],
                source_code=source(Path(__file__)))


def markdown(report):
    rows=['# W4A4 四例导航时延验证','',
          'AWQ 与 GPTQ 各自使用同一组固定开发案例 558、1164、591、1724。优先比较单步延迟 P50，同时核对 P95、均值、成功数、逐步输出和峰值显存。','']
    for model,arms in report['measurements'].items():
        winner=min(arms,key=lambda arm:arms[arm]['metrics']['http_s']['p50'])
        before=arms['baseline']['metrics']
        best=arms[winner]['metrics']
        rate=100*(1-best['http_s']['p50']/before['http_s']['p50'])
        rows.append(f"- **{model.upper()} W4A4** 的最低 P50 来自{LABEL[winner]}，从 {before['http_s']['p50']:.3f} 秒降至 {best['http_s']['p50']:.3f} 秒，降幅 {rate:.2f}%。成功数从 {before['successes']}/4 到 {best['successes']}/4。")
    rows+=['','## 导航实测','',
          '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
          '|---|---:|---:|---:|---:|---:|']
    for model,arms in report['measurements'].items():
        for arm,data in arms.items():
            m=data['metrics']
            p=m['http_s']
            rows.append(f"| {model.upper()} W4A4 {LABEL[arm]} | {m['sr']:.0%} | {m['spl']:.4f} | {p['p50']:.3f} | {p['p95']:.3f} | {data['audit']['memory']['peak_mib']:.0f} |")
    rows+=['','单步延迟取全部有效模型请求的 HTTP 往返耗时。每个实验窗口剔除预热和收尾请求。峰值显存为评测器存活期间每 200 毫秒采样的整卡最大值，含两次评测器预热。每个方案分别启动服务，所有失败案例均纳入统计。','',
           '统一使用 RTX 4070 Ti、进程内执行、UniExecutor、调度间隔 2、完整 Prefill 上限 3072、会话长度 4096、batch/TP/DP 皆为 1、64 个 64 Token KV 块及 Decode CUDA Graph。视觉和 KV 为 FP16，前缀缓存关闭，保留完整输入。沿用作者导航策略、图像历史、自然 EOS 和动作解析。temperature 为 0.3，top_p 为 0.95，max_tokens 为 512，seed 为 7，每例最多 400 步。','',
           '## 阶段时延','',
           '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for model,arms in report['measurements'].items():
        for arm,data in arms.items():
            s=data['metrics']['stages']
            rows.append(f"| {model.upper()} W4A4 {LABEL[arm]} | {s['tokens']:.2f} | {s['vision_ms']:.2f} | {s['language_prefill_ms']:.2f} | {s['forwards_per_request']:.2f} × {s['decode_ms_per_forward']:.2f} ≈ {s['decode_ms']:.2f} | {s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    rows+=['','阶段单位为毫秒，每个请求先累计再计算均值。Prefill 含预测首个 Token 的输出层，Decode 含每次实际前向的输出层。单步总时延是实测 HTTP 均值。未细分净差额用单步总时延扣除视觉编码、语言 Prefill 和 Decode 累计。模型 Prefill 包括视觉、语言和模型调用范围内的其他开销，详见下表。','',
           '| 配置 | 成功数／案例数 | 有效请求数 | 模型 Prefill（毫秒） | 实际 Decode 前向总数 | 失败案例 |',
           '|---|---:|---:|---:|---:|---|']
    for model,arms in report['measurements'].items():
        for arm,data in arms.items():
            m=data['metrics']
            rows.append(f"| {model.upper()} {LABEL[arm]} | {m['successes']}/{m['n']} | {m['requests']} | {m['stages']['model_prefill_ms']:.2f} | {m['stages']['decode_forwards']} | {', '.join(m['failed_case_ids']) or '无'} |")
    rows+=['','## 优化收益与代价','']
    for model,arms in report['measurements'].items():
        winner=min(arms,key=lambda arm:arms[arm]['metrics']['http_s']['p50'])
        rows.append(f"**{model.upper()}。** 本次四例中单步延迟 P50 最低的是{LABEL[winner]}。")
        rows.append('')
        for arm in arms:
            if arm=='baseline':
                continue
            c=report['comparisons'][model][arm]
            p=c['http_reduction_pct']
            rows.append(f"- {LABEL[arm]}相对同期原版，P50 降幅 {p['p50']:.2f}%，P95 降幅 {p['p95']:.2f}%，均值降幅 {p['mean']:.2f}%。成功数 {c['before']['successes']} → {c['after']['successes']}，完整语义轨迹一致 {c['matching_cases']['complete_semantic_trajectory_sha256']}/4。")
        if winner!='baseline':
            c=report['comparisons'][model][winner]
            q=c['case_p50_reduction_pct']
            rows+=['',f"最快方案与原版在同一步、同一输入下匹配 {c['matched_requests']} 次请求，其中 {c['same_output_among_matched']} 次输出相同。按案例分别计算，单步延迟 P50 降幅为 {q['minimum']:.2f}% 至 {q['maximum']:.2f}%。"]
        for name in ('combined','packed'):
            if name not in arms:
                continue
            kernel=arms[name]['audit']['kernel']
            cache=kernel['cache_bytes_by_layout']
            rows+=['',f"{LABEL[name]}保留原权重，新增执行缓存 {kernel['weight_cache_mib']:.0f} MiB，其中 INT8 展开缓存 {cache.get('expanded_nk',0)/2**20:.0f} MiB，INT4 重排缓存及零点表 {cache.get('packed_mma',0)/2**20:.0f} MiB。"]
        if 'packed' in arms:
            ref,new=(arms[name] for name in ('combined','packed'))
            p=report['comparisons'][model]['combined_to_packed']['http_reduction_pct']
            mem=ref['audit']['memory']['peak_mib']-new['audit']['memory']['peak_mib']
            rows+=['',f"在相同图像处理下，从第一种组合改为共享打包权重，单步延迟 P50、P95 和均值的降幅依次为 {p['p50']:.2f}%、{p['p95']:.2f}%、{p['mean']:.2f}%，峰值显存差额（前减后）为 {mem:.0f} MiB。"]
        rows.append('')
    rows+=['量化规则沿用每个 Token、每 128 通道动态量化到 −7 至 7，并使用原权重、零点、组缩放系数。Prefill 离线比较两种执行方式。一种把 W4 精确展开成 INT8 权重，并让相同的 A4 数值以字节表示后做矩阵乘。另一种对打包 W4 重排，用原生 INT4 矩阵乘，再按组精确扣除零点贡献。单 Token 比较原版、分块内核和 DP4A。正式导航按真实张量形状调用冻结配置，各路径调用数保存在 JSON。','',
           '图像优化按案例缓存历史图像特征、解码后的 RGB 和预处理结果，只编码缺失内容，按原顺序送入模型。所有组共用原版图像历史、导航策略和新系统配置。','',
           '## 固定输入内核筛选','',
           '下表取 2815 行 Prefill 输入，列出单个投影的 GPU 用时。输入为固定种子的 FP16 激活，权重来自实际检查点。每个候选先比对逐位输出，再取五轮打乱顺序的 CUDA 事件计时中位数。每种布局列记录通过门槛后可用的最快配置，未超过原版 3% 的位置回退原版。','',
           '| 权重 | 投影 | 原版（毫秒） | INT8 展开方案（毫秒） | INT4 重排方案（毫秒） | 正式采用的投影布局 |',
           '|---|---|---:|---:|---:|---|']
    for group,screen in report['offline_screen']['models'].items():
        for row in screen:
            item=row['shape']
            if item['m']!=2815:
                continue
            options=row['eligible_options']
            label={'expanded_nk':'INT8 展开','packed_mma':'INT4 重排'}[item['layout']]
            rows.append(f"| {group.split('_')[0].upper()} | {item['label']} | {item['original_ms']:.3f} | {options['expanded_nk']['ms']:.3f} | {options['packed_mma']['ms']:.3f} | {label} |")
    rows+=['','上表的正式布局对应第一轮内核筛选。每种投影保留一种额外权重布局，选型同时考虑本批原版全部请求的 Prefill 长度分布和实际 Decode 次数。打包内核的机器指令已反汇编核对为 IMMA.16864.S4.U4。[NVIDIA PTX 的 m16n8k64 矩阵片段规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16864)','',
           '随后让单 Token 的 DP4A 内核直接读取原生 INT4 Prefill 使用的打包权重，保留每组 A4 缩放系数与原版四段归约。固定输入复测分两层核对 FP16 输出并比较八种分块和零点处理组合。达到预设收益的投影切换为共享打包布局，未达到的沿用先前配置。启用共享布局的真实导航对照使用相同的图像处理，实测差异见上表。','',
           '四个开发案例中每一个成功或失败对应 25 个百分点的 SR。案例内请求共享导航轨迹，时延对这批请求有效，跨案例的质量和长尾仍需更大样本验证。','',
           '每个窗口的源文件、权重与脚本哈希、逐请求时延、逐例对照、离线筛选和实际执行回执均在同名 JSON 中。']
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window',nargs=2,metavar=('ARM','MODEL'))
    args=parser.parse_args()
    if args.window:
        arm,model=args.window
        data=window(arm,model)
        print(arm,model,data['metrics']['successes'],data['metrics']['requests'],data['metrics']['http_s'])
    else:
        result=build()
        save(OUTPUT.with_suffix('.json'),result)
        OUTPUT.with_suffix('.md').write_text(markdown(result),encoding='utf-8')
