"""CPU-only W4A8 headroom accounting with per-request Logits restored.

Counterfactuals are arithmetic budgets, never measured speedup predictions.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def dist(values):
    values = sorted(values)
    at = .95*(len(values)-1)
    return dict(n=len(values),mean=statistics.mean(values),p50=statistics.median(values),
        p95=values[math.floor(at)]+(values[math.ceil(at)]-values[math.floor(at)])*(at-math.floor(at)))


def main():
    source = ROOT/'reports/navigation_w4a8_same100_20261201.json'
    study = read(source)
    diagnosis_path = ROOT/'reports/navigation_w4a8_kernel_diagnosis_20261130.json'
    diagnosis = read(diagnosis_path)
    result = dict(status='cpu_analysis_complete',created_utc=datetime.now(timezone.utc).isoformat(),
        source=source.relative_to(ROOT).as_posix(),source_sha256=sha(source),
        diagnosis_source=diagnosis_path.relative_to(ROOT).as_posix(),diagnosis_sha256=sha(diagnosis_path),
        script_sha256=sha(Path(__file__)),groups={},counterfactual_target_http_reduction=0.10,
        execution_facts=dict(actual_decode_rows=1,old_decode_tile=dict(bm=16,bn=64,split_k=4,num_warps=4,num_stages=2),
            quantized_projections_per_forward=144,kernels_per_projection=3,projection_kernels_per_forward=432,
            current_prefill='expanded_nk exact centered INT8 cache',current_decode='original balanced packed W4A8',
            extra_resident_cache_mib=3465),
        limits=['Stage means are from raw per-request events including each matching logits event.',
            'The HTTP residual is an accounting remainder, not a direct measurement of CPU/network time.',
            'Counterfactual savings assume unchanged work and no new overhead; no measured candidate HTTP benefit.',
            'Layer0 microbenchmark extrapolations are not measured fullmodel stage breakdowns.',
            'No usable historical Nsight GPU kernel trace or achieved bandwidth/occupancy data is available.'])
    for label in ('awq_candidate','gptq_candidate'):
        group = study['groups'][label]
        rows = []
        for request in group['request_rows']:
            path = ROOT/request['timing_source']
            assert sha(path) == request['timing_sha256']
            timing = read(path)
            assert timing['index'] == request['timing_index']
            prefill = timing['steps'][0]
            decode = timing['steps'][1:]
            assert prefill['phase'] == 'prefill' and all(s['phase'] == 'decode' and s['execution_mode'] == 'replay' for s in decode)
            first_logits = prefill['timers']['logits']['cuda_interval_ms']
            decode_model = sum(s['timers']['model']['cuda_interval_ms'] for s in decode)
            decode_logits = sum(s['timers']['logits']['cuda_interval_ms'] for s in decode)
            assert len(decode) == request['decode_forwards'] and math.isclose(decode_model,request['decode_total_ms'],abs_tol=1.e-9)
            row = dict(episode_id=request['episode_id'],step=request['step'],timing_source=request['timing_source'],
                timing_sha256=request['timing_sha256'],http_ms=request['http_s']*1000,
                vision_ms=prefill['timers']['vision']['cuda_interval_ms'],
                language_prefill_including_logits_ms=prefill['timers']['language']['cuda_interval_ms']+first_logits,
                model_prefill_including_logits_ms=prefill['timers']['model']['cuda_interval_ms']+first_logits,
                prefill_logits_ms=first_logits,decode_forwards=len(decode),
                decode_model_excluding_logits_ms=decode_model,decode_logits_ms=decode_logits,
                decode_including_logits_ms=decode_model+decode_logits)
            row['http_minus_model_prefill_and_decode_ms'] = row['http_ms']-row['model_prefill_including_logits_ms']-row['decode_including_logits_ms']
            rows.append(row)
        forwards = sum(row['decode_forwards'] for row in rows)
        total_http = sum(row['http_ms'] for row in rows)
        total_decode = sum(row['decode_including_logits_ms'] for row in rows)
        total_decode_model = sum(row['decode_model_excluding_logits_ms'] for row in rows)
        total_language = sum(row['language_prefill_including_logits_ms'] for row in rows)
        required_per_forward = .1*total_http/forwards
        phases = {key:dist([row[key] for row in rows]) for key in (
            'http_ms','vision_ms','language_prefill_including_logits_ms','model_prefill_including_logits_ms',
            'prefill_logits_ms','decode_model_excluding_logits_ms','decode_logits_ms','decode_including_logits_ms',
            'http_minus_model_prefill_and_decode_ms')}
        result['groups'][label] = dict(case_count=group['case_count'],success_count=group['success_count'],sr=group['sr'],spl=group['spl'],
            http_s=group['http_s'],sampled_whole_card_peak_mib=group['sampled_whole_card_peak_mib'],
            requests=len(rows),actual_decode_forwards=forwards,returned_tokens=group['completion_tokens'],
            phase_ms=phases,decode_mean_forward_including_logits_ms=total_decode/forwards,
            decode_mean_forward_excluding_logits_ms=total_decode_model/forwards,
            required_saving_for_http_mean_10pct=dict(ms_per_request=.1*total_http/len(rows),
                ms_per_decode_forward=required_per_forward,decode_stage_including_logits_fraction=.1*total_http/total_decode,
                decode_model_excluding_logits_fraction=.1*total_http/total_decode_model,
                language_prefill_fraction=.1*total_http/total_language,
                average_saving_per_projection_us=1000*required_per_forward/144),request_rows=rows)
    micro = []
    for algorithm in ('awq','gptq'):
        relevant = [r for r in diagnosis['held_out_confirmation'] if r['algorithm'] == algorithm and r['m'] == 2815]
        assert len(relevant) == 4
        quant = sum(r['components']['activation_quantization']['p50_ms'] for r in relevant)
        projection = sum(r['p50_ms']['candidate'] for r in relevant)
        group = result['groups'][algorithm+'_candidate']
        micro.append(dict(algorithm=algorithm,m=2815,layer=0,
            sum_four_separate_quantizer_p50_ms=quant,
            extrapolated_36layer_quantizer_ms=36*quant,
            extrapolated_36layer_quantizer_fraction_http_mean=36*quant/group['phase_ms']['http_ms']['mean'],
            sum_four_separate_projection_p50_ms=projection,
            extrapolated_36layer_projection_ms=36*projection,
            caveat='Sum of independent micro medians from synthetic activations; not an additive measured fullmodel breakdown.'))
    result['prefill_micro_budget']=micro
    output = ROOT/'reports/navigation_w4a8_headroom_20261204.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# W4A8 追加内核优化预算（2026-12-04）','',
        '现有数据支持继续检查Decode内核，但尚无实测证明还能获得超过10%的端到端收益。下列预算来自已完成同100导航请求，Prefill、Decode均补入各自输出层Logits；不把候选微测当作HTTP加速。','',
        '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
        '|---|---:|---:|---:|---:|---:|']
    for label,g in result['groups'].items():
        lines.append(f"| {label} | {g['sr']:.1%} | {g['spl']:.4f} | {g['http_s']['p50']:.3f} | {g['http_s']['p95']:.3f} | {g['sampled_whole_card_peak_mib']:.0f} |")
    lines += ['', '表注：单步延迟为真实导航模型请求HTTP往返耗时；显存为原评测窗口整卡200ms采样峰值。复用原始同100的20+80案例证据，未新增导航；每批窗口包括评测器两次预热/初始化，排除服务启动、形状预热和flush。', '',
        '| 配置 | 视觉P50/P95 ms | 语言Prefill P50/P95 ms | 模型Prefill P50/P95 ms | Decode ms/实际前向 | 实际前向/返回Token |',
        '|---|---:|---:|---:|---:|---:|']
    for label,g in result['groups'].items():
        p=g['phase_ms']
        cells=[f"{p[key]['p50']:.2f}/{p[key]['p95']:.2f}" for key in ('vision_ms','language_prefill_including_logits_ms','model_prefill_including_logits_ms')]
        lines.append(f"| {label} | {' | '.join(cells)} | {g['decode_mean_forward_including_logits_ms']:.3f} | {g['actual_decode_forwards']}/{g['returned_tokens']} |")
    lines += ['', '表注：Prefill、Decode均含各自的输出层Logits。语言Prefill与模型Prefill各加预测首Token的同一次Logits，前者是后者子项；每次实际Decode前向加对应Logits后加权计算。分位数不相加，阶段事件不代替HTTP。旧报告若未含Logits，应先统一口径。','']
    for label,g in result['groups'].items():
        r=g['required_saving_for_http_mean_10pct']
        lines.append(f"{label}：HTTP均时{g['phase_ms']['http_ms']['mean']:.2f}ms，若仅优化Decode量化路径，要使HTTP均时降低10%，平均每个实际Decode前向必须省{r['ms_per_decode_forward']:.3f}ms，即当前不含Logits模型Decode区间的{r['decode_model_excluding_logits_fraction']:.1%}；摊到144个投影约{r['average_saving_per_projection_us']:.1f}微秒/投影。该阈值是预算条件，未证明可实现。")
    lines += ['', '当前Decode仍为原packed W4A8，M=1走BM16/BN64、split-K=4，每投影先A8量化，再INT8 MMA，再split归约，共144×3=432次投影kernel。CUDA Graph消除逐kernel的Python重发，但并不消除这些GPU kernel、W4解包或分组缩放。M1专用SIMT GEMV可避免16行tile中的15行无效计算；是否快于Tensor Core取决于访存与SIMT吞吐，只能由实际GPU微测确认。', '',
        '新增实验候选保持原A8整数及scale，按相同4个连续K分区逐组执行INT32点积和FP32缩放，再沿用原split归约。分别测原packed权重和复用已有expanded_nk缓存；后者不增加全模型常驻缓存。候选尚未接入服务，必须先逐位对照，再测完整模型/导航。','']
    for row in micro:
        lines.append(f"{row['algorithm'].upper()}既有M2815第0层四投影微测：激活量化各自中位数之和为{row['sum_four_separate_quantizer_p50_ms']:.3f}ms，粗略乘36层为{row['extrapolated_36layer_quantizer_ms']:.2f}ms，约HTTP均时{row['extrapolated_36layer_quantizer_fraction_http_mean']:.1%}。即使完全消除这部分也不足10%；这只是独立微测外推，不是完整模型分解。")
    lines += ['', '优先顺序：先验证专用M1 GEMV/已有expanded缓存Decode，再根据实测决定是否继续Prefill布局和流水参数；仅融合激活量化难以单独兑现10%。不改变K128权重scale、不更换A8规则、不把FP16视觉或通用HTTP优化计为量化内核收益。完整每请求来源、SHA及含Logits预算见同名JSON。','']
    output.with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({label:g['required_saving_for_http_mean_10pct'] for label,g in result['groups'].items()},ensure_ascii=False))


if __name__=='__main__':
    main()
