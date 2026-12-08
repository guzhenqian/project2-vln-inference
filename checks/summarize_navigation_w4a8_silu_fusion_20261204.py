"""CPU-only immutable snapshot of operator and paired full-model SiLU evidence."""
from datetime import datetime,timezone
import json
from pathlib import Path
from navigation_stage2_common import ROOT,read,digest
from navigation_w4a8_silu_evidence_20261204 import DEFAULT_MICRO,micro_binding,fixed_binding


def main():
    micro=micro_binding(DEFAULT_MICRO)
    fixed_path=ROOT/'logs/navigation_w4a8_next_20261204/silu_fixed_awq_abba_v1'
    binding=fixed_binding(fixed_path,'awq')
    result=read(fixed_path/'result.json')
    raw=read(ROOT/micro['source'])
    operator=[]
    for condition in ('warm_graph','cold_graph'):
        a=raw['timing']['native_inplace_silu_copy_quant_down'][condition]
        b=raw['timing']['fused_fp16_silu_a8_down'][condition]
        operator.append(dict(condition=condition,baseline_p50_ms=a['p50_ms'],candidate_p50_ms=b['p50_ms'],
            saved_p50_ms=a['p50_ms']-b['p50_ms'],p50_reduction_percent=100*(1-b['p50_ms']/a['p50_ms'])))
    sessions=[]
    for session in result['sessions']:
        cell=session['cells']['1_18'];directory=fixed_path/session['directory']
        sessions.append(dict(source=(directory/'result.json').relative_to(ROOT).as_posix(),sha256=digest(directory/'result.json'),
            mode=session['session']['prefill_mode'],requests=cell['n'],http_p50_s=cell['metrics']['http_total_s']['p50'],
            http_p95_s=cell['metrics']['http_total_s']['p95'],language_prefill_with_logits_ms=cell['metrics']['prefill_language_with_logits_ms'],
            model_prefill_with_logits_ms=cell['metrics']['prefill_model_with_logits_ms'],
            decode_with_logits_ms_per_actual_forward=cell['decode_with_logits_ms_per_actual_forward'],
            sampled_whole_card_peak_mib=session['sampled_whole_card_peak_mib'],memory_scope=session['memory_scope'],
            output_token_ids_sha256=cell['output_tokens_sha256'],silu_audit=session['silu_audit']))
    report=dict(status='complete_fixed_scope_only',generated_utc=datetime.now(timezone.utc).isoformat(),
        algorithm='awq',scope='One9-image fixed input,18 requested output Tokens,10 measured repetitions per fresh arm,AB/BA; not navigation or independent test-set accuracy',
        implementation='Fuse native SiLU-times-up with original per-token A8 quantizer; explicit FP16 intermediate rounding remains. Omit intermediate FP16 activation write/read and noncontiguous-to-contiguous copy. Down INT8 GEMM,GM16 Decode,weights and system settings unchanged.',
        new_persistent_weight_bytes=0,existing_expanded_int8_prefill_cache_mib=3465,
        timing='Prefill and Decode each include their own output Logits; Decode divisor is actual forward count. HTTP is measured. Each AB/BA pair has its own freshly measured baseline; percentiles are not averaged or pooled.',
        limitations=['Microprobe uses real layer0 weights with synthetic M2815 inputs; no HTTP extrapolation.',
            'Cold microprobe is96MiB eviction-conditioned; complete L2 invalidation is not instrumented.',
            'Fullmodel evidence here covers AWQ9-image18-token cell only; complete four-cell gate is false.',
            'Sampled whole-card peaks include excluded numerical warmups and tail; these are not the navigation measurement window or a resident-cache measurement.',
            'Combined cache/JPEG and closed-loop navigation require their own separately bound results.'],
        micro_binding=micro,operator=operator,fixed_binding=binding,sessions=sessions,comparisons=result['comparisons'])
    out=ROOT/'reports/navigation_w4a8_silu_fusion_20261204.json'
    with out.open('x',encoding='utf-8') as handle:json.dump(report,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')
    lines=['# W4A8 SiLU 与 A8 融合：独立算子与完整模型证据','',
        'AWQ 的两对同场 AB/BA 固定输入测试均保持输出 Token 完全一致。HTTP P50 下降2.21%/2.91%，语言 Prefill（含 Logits）下降7.91%/7.58%，分别节省16.58/15.84毫秒。Decode 基本不变。','',
        '这是9图、18输出 Token 的固定请求测试，每臂10次正式重复，尚不能称为完整四格、GPTQ 或导航精度通过。两对分别使用自己的新测基线，不平均分位数。','',
        '| 配置 | SR ↑ | SPL ↑ | 单步延迟 P50（秒）↓ | 单步延迟 P95（秒）↓ | 峰值显存（MiB）↓ |',
        '|---|---:|---:|---:|---:|---:|']
    for i,s in enumerate(sessions):
        label=['AB 原 GM16','AB GM16+融合','BA GM16+融合','BA 原 GM16'][i]
        lines.append(f"| {label} | — | — | {s['http_p50_s']:.6f} | {s['http_p95_s']:.6f} | {s['sampled_whole_card_peak_mib']:.0f} |")
    lines+=['','表中延迟为固定请求 HTTP 往返，不是闭环导航；SR/SPL 不适用。峰值为服务就绪后的整卡采样，目标200毫秒，包含排除计时的预热数值门和尾请求；不与正式导航窗口直接混合。新常驻权重为0，整卡峰值并非0增量。既有3465 MiB INT8 Prefill 执行缓存继续保留。','',
        '融合保留原 SiLU 公式、FP16 中间舍入、逐 Token maxabs/RN A8 规则、down 整数 GEMM 与 GM16 Decode，仅去掉中间激活写回和连续化复制。两种真实输入的全部36层都验证 FP16 激活、INT8 值和 FP32 scale 逐字节一致且有限；正式请求核验36次融合激活、36次预量化 down 交接及144投影 Decode 图，无新增编译或回退。','',
        '算子微测包含真实 gate_up/down 权重和整个 MLP 路径：热条件3.314→2.930毫秒，96 MiB 驱逐条件3.358→2.778毫秒。该结果只对应合成激活的单层算子，未乘36当作HTTP收益。','',
        'Prefill、Decode 均含各自的输出层 Logits；语言 Prefill 是模型 Prefill 的子项，Decode 单次均时按实际前向次数计算。','',
        f"原始完整模型结果：`{(fixed_path/'result.json').relative_to(ROOT).as_posix()}`。",f"机器可读来源与逐请求审计：`{out.relative_to(ROOT).as_posix()}`。"]
    with out.with_suffix('.md').open('x',encoding='utf-8') as handle:handle.write('\n'.join(lines)+'\n')
    print(out.relative_to(ROOT).as_posix())


if __name__=='__main__':main()
