"""Rebuild W8A16 pilot and same100 from navigation steps, CUDA events and memory CSVs."""
from pathlib import Path
from audit_navigation_w8a16_20261207 import AUDIT
import time
import sys

from run_navigation_w8a16_20261207 import RUN,ROOT,ARMS,MODELS,ROSTER,VISUAL,execution,binding_for,manifests,save,read,digest
from summarize_w4a16_latency_20261205 import scan_case
from summarize_w4a8_winner100_20261205 import checked_result,close,compare,memory_window,rel,source,summarize,POLICY_FIELDS
from summarize_navigation_w4a4_selected_same100_20261206 import verify_score,MEMORY_SCOPE
from audit_w4a16_visual_wide_20261205 import audit_wide_cache
from navigation_w4a16_visual_miss_20261205 import audit_visual_miss
from run_navigation_w4a16_latency_next_20261205 import audit_fast_pixels

OUT=ROOT/'reports/navigation_w8a16_20261207'
NAMES={'baseline':'原版','vision':'图像复用','kernel':'分块 Prefill','combined':'分块 Prefill＋图像复用','blas':'cuBLAS Prefill＋图像复用','blas_gemv':'cuBLAS Prefill＋专用 Decode＋图像复用'}


def window(stage,model,arm,manifest,protocol):
    receipt=RUN/stage/model/arm/'accepted.json'
    rec=read(receipt)
    path=(ROOT/rec['source']).resolve()
    assert path.is_relative_to(receipt.parent) and rec['protocol']==digest(RUN/'protocol.json')
    raw=checked_result(path,rec['sha256'])
    service,nav=path.parent/'service',path.parent/'navigation'
    src=protocol['sources'][model][arm]
    launch,effective,install=execution(service,binding_for(model),src,arm)
    assert all(digest(service/'source_snapshot'/n)==v for n,v in src.items())
    actual=read(nav/'manifest.json')
    assert all(actual[k]==manifest[k] for k in (*POLICY_FIELDS,'episodes','trajectory_ids'))
    assert raw['manifest_sha256']==digest(nav/'manifest.json') and raw['model_weights_sha256']==launch['model_weights_sha256']
    assert len(read(nav/'warmups.json'))==2 and raw['timing_start']==2 and raw['timing_navigation_first_actual_request']==4
    indices=iter((service/f'timing_{i:03d}.json',i,None) for i in range(4,raw['timing_end_exclusive']))
    cases={}
    for ep,obs in zip(raw['episodes'],read(nav/'summary.json')['episodes'],strict=True):
        eid=ep['episode_id']
        assert eid==str(obs['episode_id']) and eid not in cases
        steps=nav/f'episode_{eid}/steps.jsonl'
        case=scan_case(ep,steps,indices,raw['trajectory_evidence'][eid],raw['step_files_sha256'][rel(steps)])
        verify_score(case,obs,actual)
        case.update(batch=rel(path),origin=stage)
        cases[eid]=case
    assert next(indices,None) is None and set(cases)==set(manifest['episodes'])
    m=summarize(cases)
    assert raw['success_count']==m['successes'] and raw['actual_model_calls']==m['requests']
    close(raw['request_median_s'],m['http_s']['p50'])
    close(raw['request_p95_s'],m['http_s']['p95'])
    close(raw['spl'],m['spl'])
    mem=memory_window(nav,dict(raw,memory_sampling_target_ms=200,memory_scope=MEMORY_SCOPE))
    audit=dict(result=source(path),manifest=source(nav/'manifest.json'),acceptance=source(receipt),engine=effective,
               launch=source(service/'launch.json'),kernel=install,kernel_evidence=source(service/'w8a16_install.json'),
               memory=mem,metrics=m)
    if arm not in ('baseline','vision'):
        assert len(install['loaded_weight_checks'])==4 and all(c['max_relative_to_peak']<.005 for g in install['loaded_weight_checks'] for c in g['checks'])
        indices=[]
        for c in cases.values():
            for req in c['requests']:
                i=req['timing_index']
                route=read(service/f'w8a16_route_{i:04d}.json')
                assert route['index']==i and route['prefill_rows']==req['prompt_tokens']
                assert route['prefill']=={install['prefill'] if route['prefill_rows']>16 else 'original':144}
                assert route['decode']=={install['single_token']:144} and route['actual_decode_forwards']==req['decode_forwards']
                indices.append(i)
        audit['verified_routes']=dict(count=len(indices),first=min(indices),last=max(indices))
    if arm in VISUAL:
        visual=audit_wide_cache(path.parent,raw)
        assert visual['strict_bitwise_feature_gate'] and len(visual['case_cache_reset_receipts'])==len(cases)
        audit.update(case_cache_reset=visual['case_cache_reset_receipts'],visual_uploads=audit_visual_miss(path.parent,raw)['totals'],
                     jpeg_packed_images=audit_fast_pixels(path.parent,raw)['actual_packed_images'])
    return dict(cases=cases,audit=audit)


def build():
    full=read(ROSTER)
    four,chunks=manifests()
    protocol=read(RUN/'protocol.json')
    selected=read(RUN/'selection.json')
    assert selected['protocol_sha256']==digest(RUN/'protocol.json') and read(RUN/'status.json')['status']=='gpu_complete'
    assert protocol['original100_audit']==source(AUDIT)
    original=read(AUDIT)
    assert original['roster']==source(ROSTER)
    study={}
    for model in MODELS:
        pilot={}
        for a in ARMS:
            print('AUDIT',model,'pilot4',a,flush=True)
            pilot[a]=window('pilot4',model,a,four,protocol)
        best=selected['winners'][model]
        arms={'baseline':original['groups'][model]}
        if best!='baseline':
            a=best
            windows=[pilot[a]]
            for i,m in enumerate(chunks,1):
                print('AUDIT',model,a,'new window',i,flush=True)
                windows.append(window(f'new96/chunk{i:02d}',model,a,m,protocol))
            cases={k:c for w in windows for k,c in w['cases'].items()}
            assert sum(len(w['cases']) for w in windows)==len(cases)==100 and set(cases)==set(full['episodes'])
            cases={i:cases[i] for i in full['episodes']}
            arms[a]=dict(cases=cases,metrics=summarize(cases),windows=[w['audit'] for w in windows],
                         peak_mib=max(w['audit']['memory']['peak_mib'] for w in windows))
        before,after=arms['baseline']['cases'],arms[best]['cases']
        other=[i for i in full['episodes'] if i not in four['episodes']]
        study[model]=dict(pilot=pilot,selected=best,arms=arms,all100=compare(before,after),
            original_four_repeat=compare({i:before[i] for i in four['episodes']},pilot['baseline']['cases']),
            new96=compare({i:before[i] for i in other},{i:after[i] for i in other}))
    return dict(status='complete',study=study,roster=source(ROSTER),pilot_cases=four['episodes'],protocol=source(RUN/'protocol.json'),
                baseline_audit=source(AUDIT),selection=source(RUN/'selection.json'),summarizer=source(Path(__file__).resolve()))


HEADER=['| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |','|---|---:|---:|---:|---:|---:|']


def row(label,m,peak):
    h=m['http_s']
    return f"| {label} | {m['sr']:.0%} | {m['spl']:.4f} | {h['p50']:.3f} | {h['p95']:.3f} | {peak:.0f} |"


def markdown(d):
    lines=['# W8A16 四例筛选与百例验证','',
        'AWQ 与 GPTQ 各自采用同一份 W8 权重做前后对照。原版取自 12 月 1 日统一系统百例，经逐例审计。四例筛选同期重测原版。优化后的百例包含胜出配置的四例和同名单其余 96 例。两种权重分别冻结配置，失败案例保留。','',
        '## 百例结果','',*HEADER]
    for m,g in d['study'].items():
        for a,x in g['arms'].items():
            lines.append(row(m.upper()+' W8A16 '+('优化前' if a=='baseline' else '优化后'),x['metrics'],x['peak_mib']))
    lines+=['','单步延迟取真实 HTTP 往返时间。合并原始有效请求后计算分位数，排除预热、收尾和沿用已解析动作的步骤。峰值显存取评测器存活期间整卡每 200 毫秒采样的最大值，包含评测器的两次预热。','']
    for m,g in d['study'].items():
        x,y=g['all100'],g['new96']
        a,b=x['before'],x['after']
        lines.append(f"- **{m.upper()}** 胜出配置为{NAMES[g['selected']]}。成功数 {a['successes']}/100 → {b['successes']}/100，百例 P50、P95、均值分别降低 {x['http_reduction_pct']['p50']:.2f}%、{x['http_reduction_pct']['p95']:.2f}%、{x['http_reduction_pct']['mean']:.2f}%。新增 96 例 P50 降低 {y['http_reduction_pct']['p50']:.2f}%，成功数 {y['before']['successes']} → {y['after']['successes']}。百例逐步输出、动作和完整轨迹分别有 {x['matching_cases']['model_outputs_sha256']}、{x['matching_cases']['action_sequence_sha256']}、{x['matching_cases']['complete_semantic_trajectory_sha256']} 例相同。P99 为 {a['http_s']['p99']:.3f} → {b['http_s']['p99']:.3f} 秒，最大值为 {a['http_s']['maximum']:.3f} → {b['http_s']['maximum']:.3f} 秒。")
    lines+=['','## 四例筛选','',*HEADER]
    for m,g in d['study'].items():
        for a,w in g['pilot'].items():
            lines.append(row(m.upper()+' W8A16 '+NAMES[a],w['audit']['metrics'],w['audit']['memory']['peak_mib']))
    lines+=['','四例为 558、1164、591、1724。每种权重在成功数至少达到原版、格式错误数至多等于原版的候选中，选择 P50 最低者，P95 用于打破平局。结论适用于本次实测的配置和开发集。','',
        '## 百例阶段时延','',
        '| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m,g in d['study'].items():
        for a,v in g['arms'].items():
            s=v['metrics']['stages']
            lines.append(f"| {m.upper()} W8A16 {NAMES[a]} | {s['tokens']:.4f} | {s['vision_ms']:.2f} | {s['language_prefill_ms']:.2f} | {s['forwards_per_request']:.4f} × {s['decode_ms_per_forward']:.4f} ≈ {s['decode_ms']:.2f} | {s['residual_ms']:.2f} | {s['total_ms']:.2f} |")
    lines+=['','各阶段单位为毫秒。语言 Prefill 含预测首个 Token 的 Logits，Decode 含每次实际前向的 Logits。未细分净差额由实测 HTTP 均值扣除视觉、语言 Prefill 和 Decode 累计得到。模型 Prefill 包含视觉、语言、首个输出层及模型调用范围内其他耗时。','',
        '| 配置 | 成功数／案例数 | 有效请求数 | 模型 Prefill（毫秒） | 实际 Decode 前向总数 | 请求或格式错误数 |',
        '|---|---:|---:|---:|---:|---:|']
    for m,g in d['study'].items():
        for a,v in g['arms'].items():
            s=v['metrics']
            lines.append(f"| {m.upper()} W8A16 {NAMES[a]} | {s['successes']}/100 | {s['requests']} | {s['stages']['model_prefill_ms']:.2f} | {s['stages']['decode_forwards']} | {s['errors']} |")
    lines+=['','## 实现与对照条件','',
        'AWQ 与 GPTQ 分别保留其非对称 W8 权重、每 128 输入通道的零点和缩放因子，以及 FP16 激活。原版在矩阵乘内分块解包和反量化。分块和 cuBLAS 方案在每次多 Token 投影前，将当前投影的权重反量化到各层共用的一块 FP16 工作区，再执行 FP16 矩阵乘。各层仍持有原始打包权重。分块、cuBLAS 和专用单 Token 归约的运算顺序可能引入舍入差异，安装记录保存四种实际投影形状的数值对照。图像复用方案按案例缓存 CPU 视觉特征、JPEG 解码及预处理结果，保留完整图像历史。','',
        'RTX 4070 Ti 单卡、进程内 UniExecutor、调度间隔 2、完整 Prefill 上限 3072、会话长度 4096、batch/TP/DP 均为 1，KV 为 64 个 64 Token 的块，启用 Decode CUDA Graph，关闭前缀缓存。沿用作者策略、动作解析、自然 EOS、temperature 0.3、top_p 0.95、max_tokens 512、seed 7 和每例 400 步预算。完整失败案例、逐请求证据和所有显存采样来源见同名 JSON。']
    for m,g in d['study'].items():
        pair=g['all100']
        repeat=g['original_four_repeat']
        lines.append(f"- {m.upper()} 同期原版四例对比历史原版同四例，完整轨迹相同 {repeat['matching_cases']['complete_semantic_trajectory_sha256']}/4，P50 为 {repeat['before']['http_s']['p50']:.3f} → {repeat['after']['http_s']['p50']:.3f} 秒。百例对比中成功转失败 {len(pair['successes_lost'])} 例，失败转成功 {len(pair['successes_gained'])} 例，逐例编号见 JSON。")
    lines+=['','基线和优化版的百例测量跨日期。四例既参与挑选也计入百例，另列其余 96 例的结果。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    if '--after-gpu' in sys.argv:
        while read(RUN/'status.json')['status']!='gpu_complete':
            if read(RUN/'status.json')['status']=='interrupted':
                raise RuntimeError('GPU controller interrupted')
            time.sleep(30)
    result=build()
    save(OUT.with_suffix('.json'),result)
    OUT.with_suffix('.md').write_text(markdown(result),encoding='utf-8')
    print('COMPLETE',rel(OUT.with_suffix('.md')),flush=True)
