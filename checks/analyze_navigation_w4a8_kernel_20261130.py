"""CPU-only synthesis of W4A8 layout ablations and profiling evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'logs/navigation_w4a8_opt_20261130'
REPORT = ROOT / 'reports/navigation_w4a8_kernel_diagnosis_20261130'
COMMON = dict(bm=64, bn=128, split_k=1, num_warps=4, num_stages=2, group_m=8)
SELECTED = dict(bm=128, bn=64, split_k=1, num_warps=4, num_stages=2, group_m=8)
LAYOUTS = ['packed', 'expanded_kn', 'expanded_nk', 'repacked_nk']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lower(before, after):
    return 100.0 * (1.0 - after / before)


def inspect_nsys(arm):
    path = RUN / f'nsys_{arm}_v1.sqlite'
    con = sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True)
    tables = [row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    kernels = [name for name in tables if name.startswith('CUPTI_ACTIVITY_KIND_') and 'KERNEL' in name]
    counts = {name: con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
              for name in tables if name in ['CUPTI_ACTIVITY_KIND_RUNTIME', 'NVTX_EVENTS',
                                             'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'] or name in kernels}
    diagnostics = con.execute('SELECT severity,text FROM DIAGNOSTIC_EVENT').fetchall()
    con.close()
    return dict(arm=arm, sqlite_source=path.relative_to(ROOT).as_posix(),
                report_source=(RUN / f'nsys_{arm}_v1.nsys-rep').relative_to(ROOT).as_posix(),
                kernel_tables=kernels, kernel_trace_available=bool(kernels), row_counts=counts,
                diagnostic_events=[dict(severity=severity, text=text) for severity, text in diagnostics],
                kernel_latency_from_nsys_ms=None,
                interpretation='Nsight Systems process completed, but export contains no CUDA kernel activity table; no kernel latency can be inferred.')


def main():
    sources = [RUN / f'micro_{algorithm}_v1/result.json' for algorithm in ['awq', 'gptq']]
    sources += [RUN / 'independent_awq_v1/result.json', RUN / 'profile_old_nsys_v1/result.json',
                RUN / 'profile_candidate_nsys_v1/result.json',
                ROOT / 'checks/navigation_w4a8_opt_kernels_20261130.py', Path(__file__)]
    sources += [RUN / f'nsys_{arm}_v1{suffix}' for arm in ['old', 'candidate']
                for suffix in ['.sqlite', '.nsys-rep']]
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), status='cpu_evidence_synthesis_complete',
                  scope='Operator microbenchmarks only; fullmodel latency/navigation acceptance is separate.',
                  source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
                  same_configuration_layout_screen=[], held_out_confirmation=[], tile_comparison=[],
                  code_facts={
                      'activation_quantization_unchanged': True,
                      'weight_group128_scales_unchanged': True,
                      'candidate_still_converts_int32_partial_to_fp32_each_group': True,
                      'candidate_still_multiplies_group_scales_and_accumulates_fp32': True,
                      'new_weight_requantization': False,
                      'selected_representation': 'expanded_nk',
                      'selected_representation_meaning': 'Exact original W4 integer minus original zero, stored as signed INT8 in physical N,K layout; original packed W4 retained for decode.',
                  }, limits=[])
    for algorithm in ['awq', 'gptq']:
        data = read(RUN / f'micro_{algorithm}_v1/result.json')
        assert data['status'] == 'complete'
        # GPTQ replays the selected AWQ configuration; it is not a second
        # all-layout search. Only AWQ has the controlled layout ablations.
        for screen in (data['search'] if algorithm == 'awq' else []):
            rows = {}
            for label, cfg in [('original_tile', COMMON), ('alternative_tile', SELECTED)]:
                values = {}
                for layout in LAYOUTS:
                    matched = [c for c in screen['candidates'] if 'timing' in c
                               and c['config']['representation'] == layout
                               and all(c['config'][key] == value for key, value in cfg.items())]
                    assert len(matched) == 1
                    values[layout] = dict(p50_ms=matched[0]['timing']['p50_ms'],
                                          samples_ms=matched[0]['timing']['samples_ms'],
                                          numeric=matched[0]['numeric'],
                                          additional_resident_bytes=matched[0]['additional_resident_bytes'])
                row = dict(algorithm=algorithm, projection=screen['projection'],
                           m=screen['m'], k=screen['k'], n=screen['n'], configuration=label,
                           config=cfg, layouts=values,
                           expanded_kn_vs_packed_reduction_pct=lower(values['packed']['p50_ms'], values['expanded_kn']['p50_ms']),
                           expanded_nk_vs_packed_reduction_pct=lower(values['packed']['p50_ms'], values['expanded_nk']['p50_ms']),
                           expanded_nk_vs_kn_reduction_pct=lower(values['expanded_kn']['p50_ms'], values['expanded_nk']['p50_ms']),
                           repacked_nk_vs_packed_reduction_pct=lower(values['packed']['p50_ms'], values['repacked_nk']['p50_ms']))
                result['same_configuration_layout_screen'].append(row)
                rows[label] = row
            result['tile_comparison'].append(dict(algorithm=algorithm, projection=screen['projection'], m=screen['m'],
                expanded_nk_original_tile_ms=rows['original_tile']['layouts']['expanded_nk']['p50_ms'],
                expanded_nk_alternative_tile_ms=rows['alternative_tile']['layouts']['expanded_nk']['p50_ms'],
                reduction_pct=lower(rows['original_tile']['layouts']['expanded_nk']['p50_ms'],
                                    rows['alternative_tile']['layouts']['expanded_nk']['p50_ms'])))
        for row in data['confirmation']:
            times = {key: value['p50_ms'] for key, value in row['timings'].items()}
            result['held_out_confirmation'].append(dict(algorithm=algorithm, projection=row['projection'],
                m=row['m'], k=row['k'], n=row['n'], config=row['config'], p50_ms=times,
                candidate_vs_old_reduction_pct=lower(times['old_w4a8'], times['candidate']),
                candidate_vs_w4a16_reduction_pct=lower(times['w4a16'], times['candidate']),
                components=row['components'], numerical=row['numeric'],
                interpretation='Independent activation seed and randomized interleaved arm order; full projection includes activation quantization.'))
    independent = read(RUN / 'independent_awq_v1/result.json')
    assert independent['status'] == 'complete'
    assert all(row['full_candidate_vs_old_exact'] for row in independent['numerical'])
    result['independent_validation'] = dict(algorithm='awq', actual_checkpoint_independently_read=True,
        exact_lossless_layout_checks=len(independent['layouts']),
        numerical_cases=len(independent['numerical']),
        all_candidate_vs_old_bitwise_equal=True,
        max_candidate_vs_cpu_int64_fp64_relative_l2=max(r['candidate']['relative_l2'] for r in independent['numerical']),
        finite_all=True, sampled_cpu_reference=True, full_activation_cpu_integer_scale_exact=True)
    result['compiled_resource_examples'] = [row for row in independent['kernel_resources']
        if row['layer'] == 0 and row['m'] == 2815]
    result['profiling'] = dict(nsys=[inspect_nsys(arm) for arm in ['old', 'candidate']],
        ncu=dict(status='failed', error='Unknown Error on device 0',
                 source='Root-runner message; no hardware-counter result used by this synthesis.'),
        measured_tensor_core_utilization=None, measured_occupancy=None,
        measured_bandwidth_saturation=None, measured_warp_stall_breakdown=None)
    k_n = {(r['k'], r['n']) for r in result['held_out_confirmation'] if r['algorithm'] == 'awq'}
    result['memory_tradeoff'] = dict(extra_exact_int8_weights_bytes=sum(k*n for k,n in k_n) * 36,
        extra_exact_int8_weights_mib=sum(k*n for k,n in k_n) * 36 / 2**20,
        original_packed_decode_weights_retained=True, original_scales_shared=True,
        meaning='Storage estimate for 144 expanded projections; not measured fullmodel peak GPU memory.')
    result['conclusions'] = [
        'The same-config screens support a material effect from weight representation and layout; tile tuning alone is not the explanation.',
        'Exact expansion into INT8 KN removes runtime unpack/zero-subtraction while changing resident bytes/code generation; the timing difference is not an isolated unpack instruction cost.',
        'Changing expanded KN to expanded NK with the same launch config preserves arithmetic/storage size while materially improving full projection timing, supporting the importance of physical layout and resulting generated memory/tensor-core dataflow.',
        'The successful expanded NK kernel still performs K128 INT32-to-FP32 partial-sum scaling; therefore this operation is not demonstrated to be the dominant cause of the old slow kernel or an unavoidable barrier to faster-than-W4A16 operators.',
        'Both actual compiled example kernels report zero register spills. Old 255 versus candidate 248 registers and different shared memory cannot be read as occupancy/utilization measurements or proof of a spill bottleneck.',
        'Nsight Compute failed, and Nsight Systems exported no CUDA kernel activity; hardware-counter bottleneck attribution remains unresolved.',
        'Operator acceleration is genuine under held-out event timing, but fullmodel prefill/HTTP and navigation quality must be reported separately. Expanded residency spends extra memory and is not packed-W4-only deployment.',
    ]
    result['limits'] = [
        'Seven-sample search timings were sequential, not randomized interleaved layout trials; directional effects are stronger than exact percentage attribution.',
        'Held-out confirmation interleaves W4A16, old W4A8 and the selected candidate, but does not independently reconfirm every intermediate layout.',
        'CUDA event intervals include complete submitted paths and possible dispatch gaps. Component medians cannot be added/subtracted to infer exclusive operation costs.',
        'Same tile/warp/stage settings suppress a configuration confound; representation changes also change generated load/unpack code and memory traffic.',
        'Resource metadata comes from selected candidate versus original configuration, not identical-config binary ablations.',
        'Synthetic activations and selected real weight layers are not full navigation inputs; the independent gate checks arithmetic implementation, not task quality.',
    ]
    REPORT.with_suffix('.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    md = ['# W4A8 内核诊断：布局、预展开与分组缩放', '',
          '结论：原实现没有充分发挥 INT8 计算能力；启动期精确预展开与 NK 物理布局带来了显著算子收益。成功候选仍保留逐 K128 组的 FP32 缩放，所以不能再把“分组缩放本身”直接断言为主要瓶颈。', '',
          '本文只汇总算子级证据，不代替完整 Prefill、HTTP、导航 SR/SPL 或峰值显存验收。', '',
          '## 同配置布局对照', '',
          'AWQ 第 0 层、M=2815，BM64/BN128、split-K=1、4 warps、2 stages、group-M=8；所有列都含激活量化与投影。单位 ms。每个候选7次热测，顺序筛选，非交错布局复测。', '',
          '| 投影 | 原 packed | 精确展开 KN | 精确展开 NK | 重打包 W4 NK | NK 相对 packed 降幅 |',
          '|---|---:|---:|---:|---:|---:|']
    for row in result['same_configuration_layout_screen']:
        if row['algorithm'] == 'awq' and row['m'] == 2815 and row['configuration'] == 'original_tile':
            v = row['layouts']
            md.append('| ' + row['projection'] + ' | ' + ' | '.join(f"{v[name]['p50_ms']:.3f}" for name in LAYOUTS)
                      + f" | {row['expanded_nk_vs_packed_reduction_pct']:.1f}% |")
    md += ['', '预展开 KN 相对 packed 的改善不能直接命名为“解包耗时”：它同时改变了显存表示、代码生成与访存。KN→NK 在同 launch 配置下保持整数、scale 和常驻字节相同，结果支持物理布局及其生成的数据流是重要因素。重打包 W4 NK 仍在运行时解包，收益较小。', '',
           '## 独立交错确认', '',
           'M=2815，独立激活 seed，20次随机交错测量。候选均为 expanded_nk、BM128/BN64、split-K=1；单位 ms。', '',
           '| 算法 | 投影 | W4A16 | 旧 W4A8 | 候选 W4A8 | 相对旧版降幅 | 相对 W4A16 降幅 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for row in result['held_out_confirmation']:
        if row['m'] == 2815:
            v = row['p50_ms']
            md.append(f"| {row['algorithm'].upper()} | {row['projection']} | {v['w4a16']:.3f} | {v['old_w4a8']:.3f} | {v['candidate']:.3f} | {row['candidate_vs_old_reduction_pct']:.1f}% | {row['candidate_vs_w4a16_reduction_pct']:.1f}% |")
    md += ['', '## 正确性与资源证据', '',
           f"AWQ 独立检查完成 {len(independent['layouts'])} 次完整布局校验及 {len(independent['numerical'])} 个数值案例；候选输出均与旧 W4A8 逐位一致。实际 checkpoint SHA、CPU 激活整数/scale、抽样 CPU INT64 点积＋FP64 缩放参考均通过。输入覆盖随机、零及有限大离群值，不能由此替代导航质量验收。", '',
           '| 编译资源示例：gate/up、M2815 | 旧 W4A8 | 候选 |',
           '|---|---:|---:|', '| registers/thread | 255 | 248 |', '| spills | 0 | 0 |', '| shared memory/bytes | 33280 | 41984 |', '',
           '这是实际编译 handle 的资源元数据，不是硬件利用率。两边均无编译器报告的 spilling，不能声称通过消除 spilling 获益；也不能把寄存器数量下降解释成已测得 occupancy 上升。', '',
           '## Profiling 限制', '',
           'Nsight Compute 运行失败：Unknown Error on device 0。Nsight Systems 两次采集进程虽然完成，但 CPU 导出的 SQLite 均没有 CUDA kernel activity 表，cuda_gpu_kern_sum 明确跳过。因此没有可用的 Nsight GPU kernel 时间、Tensor Core 利用率、带宽饱和度或 warp stall 分解。当前速度结论基于 CUDA event 微测，不以 CPU CUDA API 时长冒充 GPU kernel 时长。', '',
           '## 成本与解释边界', '',
           f"全144投影精确预展开估计额外常驻 {result['memory_tradeoff']['extra_exact_int8_weights_mib']:.0f} MiB；仍保留原 packed W4 供 decode，scale共享。它保留 W4 数值信息，但 GPU 上另存一份 INT8 表示，不能称为保持纯 W4 常驻内存成本。此值也不是整模型峰值显存。", '',
           '正确修正后的归因：旧 W4A8 的运行时解包路径和物理布局/生成数据流存在显著优化空间。分组缩放是保留的计算成本，但本轮数据已经反驳“只要存在这段缩放就无法超过 W4A16”的说法；各硬件瓶颈的精确贡献仍未测得。', '',
           '原始证据与 SHA、两种 tile 的完整 AWQ 布局对照、AWQ/GPTQ 独立确认及诊断日志见同名 JSON。GPTQ 复用已选配置，没有重复四布局搜索。']
    REPORT.with_suffix('.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=result['status'], json=str(REPORT.with_suffix('.json')),
                         markdown=str(REPORT.with_suffix('.md'))), ensure_ascii=False))


if __name__ == '__main__':
    main()
