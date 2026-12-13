"""Render only the completed, independently audited next-best summary JSON.

No services, model imports, new measurements or edits to existing reports.
All percentages are calculated from each named experiment's own measurements.
"""
import argparse
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NAV_HEADER='| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |'
STAGE_HEADER='| 配置 | 平均返回 Token 数 | 视觉编码 | 语言 Prefill | Decode 累计（平均实际次数 × 单次均时） | 未细分净差额 | 单步总时延 |'


def number(value,digits=2):
    assert isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    return f'{value:.{digits}f}'


def change(value):
    if abs(value)<.005:return '基本持平'
    return ('下降' if value>0 else '上升')+number(abs(value))+'%'


def reduction(a,b):
    assert a>0 and b>0
    return 100*(1-b/a)


def display_path(path):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    text=path.resolve().as_posix()
    if text.startswith('/mnt/') and len(text)>6 and text[6]=='/':
        text=text[5].upper()+':/'+text[7:]
    return text


def link(label,item):
    value=item['file'] if isinstance(item,dict) else str(item)
    return f'[{label}](<{display_path(value)}>)'


def links(*pairs):
    return ' '.join(link(label,item) for label,item in pairs)


def service_label(winner):
    """The actual selected entry point controls the implementation description."""
    source=Path(winner['service_source']).name
    pieces=['GM16 Decode']
    if 'silu' in source:pieces.append('SiLU/A8 融合')
    if 'gpu64' in source:pieces.append('GPU 热64 / CPU 冷视觉缓存')
    elif 'selective' in source or ('silu_cpu' in source):pieces.append('CPU 视觉缓存（选择性投影补齐）')
    elif 'pixels' in source:pieces.append('CPU 像素复用')
    elif 'vision' in source:pieces.append('视觉缓存')
    if 'jpeg' in source:pieces.append('JPEG/预处理复用')
    if len(pieces)==1 and 'groupmajor' not in source:pieces.append(f'入口 `{source}`')
    return ' + '.join(pieces)


def stage_table(rows):
    lines=[STAGE_HEADER,'|---|---:|---:|---:|---:|---:|---:|']
    for label,s in rows:
        lines.append('| '+label+' | '+number(s['mean_returned_tokens'],4)+' | '+number(s['vision_ms'])+' | '+
            number(s['language_prefill_ms'])+' | '+number(s['decode_mean_forward_count'],4)+' × '+
            number(s['decode_ms_per_forward'],4)+' ≈ '+number(s['decode_ms'])+' | '+number(s['residual_ms'])+
            ' | '+number(s['step_total_ms'])+' |')
    lines+=['','模型 Prefill 均值为 '+'，'.join(label+' '+number(s['model_prefill_ms'])+'毫秒' for label,s in rows)+'。']
    return lines


def screening_label(name):
    if name=='approximate_feature_cache':return '近似视觉特征缓存'
    if name.startswith('byte_fixed'):return '字节重排 Decode（完整模型 AB/BA）'
    if name.startswith('silu_fixed'):return 'SiLU/A8 融合（完整模型固定输入）'
    if name.startswith('awq_silu'):return 'SiLU/A8 融合（单层算子）'
    if name.startswith('awq_prefill'):return 'Prefill 布局与较宽 GEMM 配置（算子）'
    if name.startswith('awq_decode'):return '字节解包/物理分块 Decode（算子）'
    if 'gpu64' in name:return 'GPU 热64 / CPU 冷视觉缓存 + JPEG'
    if 'selective_jpeg' in name:return 'CPU 选择性视觉缓存 + JPEG'
    if 'selective' in name:return 'CPU 选择性投影补齐视觉缓存'
    if 'pixels' in name:return 'CPU 像素复用'
    if 'padded' in name:return '视觉补齐缓存'
    return name


def screening_rows(trials):
    rows=[]
    for name,item in trials.items():
        if name=='approximate_feature_cache':
            r=item['rejection']
            note=f"案例 {r.get('episode_id','未记录')} 在第 {r.get('first_different_step','未记录')} 步出现模型输出差异，未作为纯提速方案验收。"
        else:
            comparisons=item.get('comparisons',[])
            pieces=[]
            for c in comparisons:
                label=c.get('algorithm','').upper()
                if 'pair_index' in c:label+=f" 第{c['pair_index']+1}对"
                if 'cell' in c:label+=' '+str(c['cell'])
                metrics=[]
                for key,title in [('p50_reduction_percent','P50'),('p95_reduction_percent','P95')]:
                    if key in c:metrics.append(title+change(c[key]))
                if metrics:pieces.append((label.strip()+' ' if label.strip() else '')+'、'.join(metrics))
            note='。'.join(pieces)
            if not note:
                note='算子结果已留存。' if name.startswith(('awq_','gptq_')) else '独立结果已留存。'
            if item.get('strict_gate_passed') is True:note+=' 所测严格数值门通过。'
            elif item.get('strict_gate_passed') is False:note+=' 严格数值门未通过。'
            if item.get('status')!='complete':note+=f" 记录状态为{item.get('status','未记录')}。"
            if 'reaudited' in name or 'audit_v2' in name:note+=' 独立重审，未新增 GPU 评测。'
        rows.append('| '+screening_label(name)+' | '+note.replace('|','／')+' | '+link(name,item['source'])+' |')
    return rows


def render(data,input_path):
    assert data['status']=='complete'
    assert data['natural_navigation_cases_per_method']==4 and data['heldout_development_histories_per_method']==12
    assert set(data['methods'])=={'awq','gptq'}
    methods=data['methods']
    lines=['# W4A8 后续优化实验','',
        '本轮在已验收的 GM16 Decode 和 INT8 Prefill 执行缓存上，检查三项具体优化。','',
        '1. 复用同一导航案例中已经出现过的历史图。当前9图请求中，RGB内容、模型和预处理配置相同的图可直接取回主视觉特征及三份 DeepStack FP16 特征，省去重复视觉编码。',
        '2. 对字节相同的 JPEG，复用解码后的 RGB 图像和原生预处理张量，减少重复解码、缩放和图像张量准备。',
        '3. 把 SiLU 乘法与 down 投影前的逐 Token A8 量化融合。保留原 FP16 舍入，省去中间 FP16 激活的写回、读入及连续化复制。','',
        '以下收益均相对同系统的上一轮 GM16 基线。视觉和 JPEG 复用是系统优化，SiLU/A8 是内核优化，不重复计入此前的系统或量化收益。']
    for method in ('awq','gptq'):
        r=methods[method];c=r['closed_loop_vs_previous_best'];h=r['disjoint_replay']
        assert c['matching_all_inputs_actions_outputs_usage_trajectories'] and h['output_token_ids_equal']
        assert r['baseline']['case_count']==r['winner']['case_count']==4
        lines+=['',f"**{method.upper()}** 选中 {service_label(r['winner'])}。四例导航 P50{change(c['p50_reduction_pct'])}，十二例历史回放 P50{change(h['p50_reduction_pct'])}、P95{change(h['p95_reduction_pct'])}。"+
            links(('四例结果',r['winner']['source']),('十二例结果',h['source']))]
    cpu,gpu=data['selection']['awq_four_case_candidates']
    median_delta=(cpu['p50_s']-gpu['p50_s'])*1000
    tail_delta=(gpu['p95_s']-cpu['p95_s'])*1000
    lines+=['',f"两种权重都选用 CPU 保存视觉特征。AWQ 四例中，额外使用 375 MiB 显存保存近期特征只让 P50 快 {number(median_delta,2)} 毫秒，P95 却慢 {number(tail_delta,2)} 毫秒。选择记录早于十二例回放。"+link('方案选择记录',data['selection_source'])]
    lines+=['','## 四例闭环导航','',NAV_HEADER,'|---|---:|---:|---:|---:|---:|']
    for method in ('awq','gptq'):
        for arm,title in [('baseline','GM16 基线'),('winner','选中组合')]:
            v=methods[method][arm]
            lines.append(f"| {method.upper()} {title} | {number(100*v['sr'])}% | {number(v['spl'],4)} | {number(v['http_p50_s'],6)} | {number(v['http_p95_s'],6)} | {number(v['sampled_whole_card_peak_mib'],0)} |")
    lines+=['','两臂的输入、输出、usage、动作和完整语义轨迹一致，失败案例保留。延迟来自全部正式模型请求的 HTTP 往返。整卡显存按约200毫秒采样，覆盖评测器窗口及两次预热，排除启动、形状检查和尾请求。']
    for method in ('awq','gptq'):
        r=methods[method];v=r['winner'];c=r['closed_loop_vs_previous_best']
        lines+=['',f"{method.upper()} 成功 {v['success_count']}/{v['case_count']} 例，共 {v['stages']['requests']} 次模型请求。组合 P95{change(c['p95_reduction_pct'])}，平均单步时延{change(c['step_mean_reduction_pct'])}。"+
            links(('基线',r['baseline']['source']),('实际组合入口',v['service_source']))]
    lines+=['','## 单步阶段时延','', '以下为正式请求的均值，单位毫秒。','']
    rows=[(m.upper()+(' 基线' if a=='baseline' else ' 组合'),methods[m][a]['stages']) for m in ('awq','gptq') for a in ('baseline','winner')]
    lines+=stage_table(rows)
    lines+=['','视觉编码计时覆盖本次缺失图像的计算、缓存特征传输和按输入顺序拼接。JPEG 解码和 CPU 预处理计入单步总时延。语言 Prefill 含首个输出的 Logits，Decode 含各次实际前向的 Logits，单次均时按实际前向数计算。模型 Prefill 包含视觉和语言子阶段，未细分净差额用单步总时延减去视觉编码、语言 Prefill 和 Decode 累计得到。'+links(('阶段数据',input_path))]
    lines+=['','## 另外十二个开发案例的历史回放','',
        '每种权重使用另外十二例的冻结连续请求，每例最多十二条，每例开始清空图像缓存。两臂真实 Token ID、输出字节、usage、结束原因和 Decode 次数一致。','',
        '| 配置 | 请求数 | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 相对 GM16 的 P50 降幅 | 相对 GM16 的 P95 降幅 | 峰值显存（MiB）↓ |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in ('awq','gptq'):
        h=methods[method]['disjoint_replay'];base=h['baseline']
        for arm,title in [('baseline','GM16 基线'),('pure_kernel','纯 SiLU/A8'),('candidate','选中组合')]:
            v=h[arm]
            gains=['—','—'] if arm=='baseline' else [number(reduction(base[k],v[k]))+'%' for k in ('http_p50_s','http_p95_s')]
            lines.append(f"| {method.upper()} {title} | {h['requests']} | {number(v['http_p50_s'],6)} | {number(v['http_p95_s'],6)} | {gains[0]} | {gains[1]} | {number(v['sampled_whole_card_peak_mib'],0)} |")
    lines+=['','正降幅表示更快，负值表示变慢。各臂从原始请求重算分位数，不平均 P50/P95。回放共同返回 Token ID，显存只采正式客户端窗口，数据不与导航合并。']
    for method in ('awq','gptq'):
        h=methods[method]['disjoint_replay'];pure=h['pure_kernel'];attr=pure['attribution']
        slower=[c for c in h['per_case'] if c['p50_reduction_pct']<0]
        worst=sorted(h['per_case'],key=lambda c:c['p50_reduction_pct'])[:3]
        worst_text='，'.join(f"{c['episode_id']}（{c['n']}请求）{change(c['p50_reduction_pct'])}" for c in worst)
        order='→'.join('基线' if x=='baseline' else '组合' if x=='candidate' else str(x) for x in h['order'])
        lines+=['',f"**{method.upper()}** 按{order}运行，再测纯 SiLU。组合逐请求更快 {h['paired_faster']}/{h['requests']} 次，{len(slower)}/12例的 P50 变慢。P50收益最弱三例为 {worst_text}。"+
            links(('逐请求与逐例对照',h['source']),('纯 SiLU 对照',pure['source']))]
        cold=h['cache_cold_vs_later'];iv=h['cluster_bootstrap_95pct_case_mix']
        lines+=['',f"{method.upper()} 首请求 {cold['first_call']['requests']} 条的 P50{change(cold['first_call']['p50_reduction_pct'])}，后续 {cold['later_calls']['requests']} 条{change(cold['later_calls']['p50_reduction_pct'])}。案例簇重采样的95%降幅区间为 P50 [{number(iv['0.5'][0])}%, {number(iv['0.5'][1])}%]，P95 [{number(iv['0.95'][0])}%, {number(iv['0.95'][1])}%]。"]
        historical=[h[a]['requests_matching_historical_output'] for a in ('baseline','candidate')]
        lines+=['',f"{method.upper()} 基线与组合分别有 {historical[0]}/{h['requests']}、{historical[1]}/{h['requests']} 条输出与原历史记录相同。配对平均节省为基线→组合 {number(attr['mean_baseline_to_winner_saved_s']*1000)}毫秒、基线→纯 SiLU {number(attr['mean_baseline_to_pure_saved_s']*1000)}毫秒、纯 SiLU→组合 {number(attr['mean_pure_to_winner_saved_s']*1000)}毫秒。"+
            ('选中组合含相同融合。' if attr['winner_contains_same_fusion'] else '选中组合不含融合，纯 SiLU 是独立备选。')+links(('原始归因数据',pure['source']))]
    lines+=['','十二例阶段均值沿用上表口径。','']
    rows=[(m.upper()+' '+title,methods[m]['disjoint_replay'][arm]['stages']) for m in ('awq','gptq') for arm,title in [('baseline','基线'),('pure_kernel','纯 SiLU'),('candidate','组合')]]
    lines+=stage_table(rows)
    lines+=['',links(('阶段数据',input_path)),'','## 候选筛查','',
        '| 候选 / 层级 | 实际观察 | 原始证据 |','|---|---|---|']
    lines+=screening_rows(data['screening_evidence'])
    lines+=['','## 成本与实验边界','',
        '双方继承约3465 MiB INT8 Prefill 执行缓存和 GM16 约13.54 MiB 的零点表示增量，不能称为仅 W4 常驻。SiLU 融合不新增权重副本，整卡峰值仍以实测为准。'+links(('既有缓存成本','reports/navigation_w4a8_further_optimization_20261204.md'))]
    for method in ('awq','gptq'):
        r=methods[method];v=r['winner'];cache=v.get('cache',{})
        details=[f"{method.upper()} 整卡峰值较基线 {v['sampled_whole_card_peak_mib']-r['baseline']['sampled_whole_card_peak_mib']:+.0f} MiB"]
        if cache:
            details +=[f"视觉命中 {cache['feature_hit_slots']}/{cache['image_slots']} 槽",
                f"特征缓存逻辑峰值 {number(cache['max_cache_bytes']/2**20)} MiB",
                f"CPU→GPU / GPU→CPU 累计传输 {number(cache['transfer_bytes_to_gpu']/2**20)} / {number(cache['transfer_bytes_to_cpu']/2**20)} MiB"]
            if 'gpu_hot' in cache:
                g=cache['gpu_hot'];details +=[f"GPU上限 {g['max_entries']} 图、{number(g['logical_byte_limit']/2**20,0)} MiB，总容量 {g['total_capacity']} 图",
                    f"实际 GPU / CPU 特征存储峰值 {number(g['observed_peak_logical_gpu_bytes']/2**20)} / {number(g['observed_peak_logical_cpu_bytes']/2**20)} MiB"]
            if 'jpeg_preprocess' in cache:
                j=cache['jpeg_preprocess'];details +=[f"JPEG / 预处理命中 {j['decoded_hits']} / {j['prepared_hits']}，总 {j['slots']} 槽",
                    f"CPU 预处理 / 解码图像逻辑峰值 {number(j['measured_host_pixel_payload_peak_bytes']/2**20)} / {number(j['measured_decoded_image_storage_estimated_peak_bytes']/2**20)} MiB"]
        lines+=['','。'.join(details)+'。'+links(('成本数据',v['source']))]
    applicability=data.get('cache_applicability')
    if applicability:
        parts=[]
        for method in ('awq','gptq'):
            scopes=applicability['scopes'][method];full=scopes['all100_full_history'];short=scopes['holdout12_prefix12']
            f=full['pooled_slot_weighted_rates'];v=short['pooled_slot_weighted_rates']
            vk='visual_historical_hit_slots_over_all_slots';jk='jpeg_decode64_historical_hit_slots_over_all_slots'
            parts.append(f"{method.upper()} 历史全100例（{full['counts']['requests']}请求）/十二例短历史的潜在视觉命中率 {number(100*f[vk])}% / {number(100*v[vk])}%，JPEG64 命中率 {number(100*f[jk])}% / {number(100*v[jk])}%")
        lines+=['','。'.join(parts)+'。这只是请求键模拟，说明命中依赖历史长度，不生成新的百例时延或精度。'+links(('缓存适用范围',applicability['source']))]
    lines+=['',
        '四例用于筛选。十二例与四例不重叠，但仍是开发案例的固定历史回放，不产生新的 SR/SPL，也不是独立最终测试集。纯 SiLU 第三臂顺序运行，均值差仅作描述，不能作为独立因果贡献。重采样区间只反映案例组成变化。',
        '',
        '算子微测、固定输入和导航结果分别报告。缓存逻辑容量不等于整卡峰值或主机 RSS。所有传输、哈希、复制和缓存处理成本保留在 HTTP 时延内。',
        '',
        '配置沿用进程内 UniExecutor、prefill_interval=2、完整 Prefill 上限3072 Token、session_len=4096、batch/TP/DP=1、KV 64×64 Token 和 Decode CUDA Graph。关闭前缀缓存与额外 Token 压缩，视觉和 KV 为 FP16。导航使用自然 EOS、temperature=0.3、top_p=0.95、max_tokens=512、seed=7及400步预算，原策略和动作解析不变。'+links(('完整数据与来源SHA',input_path))]
    reference=Path(methods['awq']['winner']['source']['file']).parents[1]
    other=Path(methods['gptq']['winner']['source']['file']).parents[1]
    lines+=['','复现整例导航可使用同一控制器。参数、案例顺序和源码哈希记录在两种权重各自的运行协议里。'+links(
        ('导航控制器','checks/run_navigation_w4a8_silu_combined_v2_20261204.py'),('AWQ 协议',reference/'protocol.json'),
        ('GPTQ 协议',other/'protocol.json'),('固定历史回放控制器','checks/run_w4a8_next_holdout_replay_20261204.py'))]
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('reports/navigation_w4a8_next_best_20261204.md'))
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    source=(ROOT/args.input).resolve() if not args.input.is_absolute() else args.input.resolve()
    output=(ROOT/args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    assert source.is_relative_to(ROOT/'reports') and source.suffix=='.json'
    assert output.parent==ROOT/'reports' and output.suffix=='.md'
    body=render(json.loads(source.read_text(encoding='utf-8')),source)
    if args.check_only:
        print(json.dumps(dict(status='render_checked',characters=len(body),output=str(output),file_written=False),ensure_ascii=False));return
    with output.open('x',encoding='utf-8') as handle:handle.write(body)
    print(str(output))


if __name__=='__main__':main()
