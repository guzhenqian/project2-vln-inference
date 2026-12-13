"""CPU-only evidence summary for isolated W4A8 M1 Decode kernel probes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'logs/navigation_w4a8_decode_20261204'
RUNS = (
    'awq_m1_v1', 'awq_dp4a_v1', 'awq_dp4a_layer18_v1',
    'awq_dp4a_layer35_v1', 'gptq_dp4a_layer0_v1',
    'gptq_dp4a_layer18_v1', 'gptq_dp4a_layer35_v1',
    'awq_seqsplit_v1', 'awq_groupmajor0_v1',
)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    result = dict(
        status='complete_snapshot', generated_utc=datetime.now(timezone.utc).isoformat(),
        scope='Operator evidence only; no navigation SR/SPL claims.',
        measurement=dict(
            units='microseconds', statistic='sum of four separate projection P50 values; not a measured layer P50',
            includes='A8 activation quantization + W4A8 projection + final split reduction where present',
            excludes='weight conversion, graph capture, warmup, eviction kernel, model Logits and HTTP',
            cold='One CUDA Graph replay after 96 MiB eviction; full L2 invalidation not instrumented',
            warm='16 captured repetitions, per-repetition time; v2+ also replays warm graph before timing',
            inputs='Real frozen checkpoint weights; synthetic FP16 M1 activations',
            extrapolation='36 times a projection median sum is only a budget estimate, not an end-to-end prediction'),
        source_hashes_match_current=True, runs=[], not_complete=[])
    for name in RUNS:
        path = LOGS / name / 'result.json'
        if not path.exists():
            result['not_complete'].append(dict(run=name, reason='not_present'))
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['status'] != 'complete':
            result['not_complete'].append(dict(run=name, reason=data['status']))
            continue
        rows = data['projection_results']
        assert {row['projection'] for row in rows} == {'qkv', 'o', 'gate_up', 'down'}
        assert len(rows) == 4
        source_match = {file: sha(ROOT / 'checks' / file) == expected
                        for file, expected in data['source_sha256'].items()}
        result['source_hashes_match_current'] &= all(source_match.values())
        arms = {}
        for arm in rows[0]['candidates']:
            items = [row['candidates'][arm] for row in rows]
            assert all('timing' in item for item in items)
            byte_verified = all(
                all(g.get('bitwise_equal') and g.get('finite') for g in item.get('numeric', []))
                and item.get('graph_numeric', {}).get('bitwise_equal')
                and item.get('graph_numeric', {}).get('finite')
                and len(item.get('dynamic_graph_numeric', [])) == 2
                and all(g[mode].get('bitwise_equal') and g[mode].get('finite')
                        for g in item.get('dynamic_graph_numeric', []) for mode in ('unit', 'repeated'))
                for item in items)
            sums = {mode: sum(item['timing'][mode]['p50_ms'] * 1000 for item in items)
                    for mode in ('cold_graph', 'warm_graph')}
            arms[arm] = dict(sum_projection_p50_us=sums, strict_byte_finite_dynamic_graph_verified=bool(byte_verified),
                             per_projection={row['projection']: {
                                 mode: row['candidates'][arm]['timing'][mode]['p50_ms'] * 1000
                                 for mode in ('cold_graph', 'warm_graph')} for row in rows})
        baseline = arms['old_packed_mma']['sum_projection_p50_us']
        for arm in arms.values():
            arm['reduction_vs_old_pct'] = {
                mode: (1 - arm['sum_projection_p50_us'][mode] / baseline[mode]) * 100
                for mode in baseline}
        result['runs'].append(dict(run=name, source=str(path.relative_to(ROOT)), source_sha256=sha(path),
                                   algorithm=data['algorithm'], layer=rows[0]['layer'],
                                   source_code_hashes_match_current=source_match,
                                   model_weights_sha256=data.get('model_weights_sha256'), arms=arms))
    fixed = LOGS / 'fixed_awq_v1/result.json'
    if fixed.exists():
        data = json.loads(fixed.read_text(encoding='utf-8'))
        if data['status'] == 'complete':
            sessions = {s['session']['decode_mode']: s for s in data['sessions']}
            old, new = sessions['old_packed_mma']['cells'], sessions['repacked_dp4a_bn16']['cells']
            cells = []
            for key in old:
                a, b = old[key], new[key]
                assert a['semantic_payload_sha256'] == b['semantic_payload_sha256']
                assert a['output_tokens_sha256'] == b['output_tokens_sha256']
                assert a['output_sequences_identical'] and b['output_sequences_identical']
                cells.append(dict(cell=key, repeats=a['n'],
                    http_p50_old_s=a['metrics']['http_total_s']['p50'],
                    http_p50_new_s=b['metrics']['http_total_s']['p50'],
                    http_p50_reduction_pct=(1-b['metrics']['http_total_s']['p50']/a['metrics']['http_total_s']['p50'])*100,
                    decode_including_logits_old_ms=a['decode_with_logits_ms_per_actual_forward'],
                    decode_including_logits_new_ms=b['decode_with_logits_ms_per_actual_forward'],
                    actual_decode_forwards_old=a['actual_decode_forwards'],
                    actual_decode_forwards_new=b['actual_decode_forwards']))
            result['separate_fullmodel_fixed_evidence'] = dict(source=str(fixed.relative_to(ROOT)),
                source_sha256=sha(fixed), cells=cells,
                boundary='Fixed inputs and fixed output lengths, not natural-EOS navigation. Prefill cache unchanged. Decode includes corresponding Logits, weighted by actual forward count.')
    output = ROOT / 'reports/navigation_w4a8_decode_micro_20261204.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    lines = [
        '# W4A8 Decode 内核微测证据（2026-12-04）', '',
        '已验证的统一候选是 packed-NK DP4A BN16：AWQ/GPTQ 各第 0、18、35 层的四类真实权重均通过严格字节、有限值及动态 CUDA Graph 输出校验。原始 W4 数值与 A8 规则保持不变。', '',
        '下表为四个独立投影各自 P50 之和，不是完整层的实测 P50。单位为微秒，越低越好；冷条件是在 96 MiB 驱逐操作后的单次 Graph replay，未直接测量 L2 完全失效；热条件为捕获 16 次的单次摊销。计时包括激活量化、投影和 split 归约，不含 Logits、HTTP 或启动重排。输入是合成 FP16 M1 激活，权重来自真实冻结模型。', '',
        '| 权重 / 层 | 原内核冷条件（µs）↓ | DP4A BN16 冷条件（µs）↓ | 降幅 | 原内核热条件（µs）↓ | DP4A BN16 热条件（µs）↓ |',
        '|---|---:|---:|---:|---:|---:|']
    for run in result['runs']:
        if 'seqsplit' in run['run'] or 'groupmajor' in run['run'] or 'repacked_dp4a_bn16' not in run['arms']:
            continue
        old = run['arms']['old_packed_mma']['sum_projection_p50_us']
        arm = run['arms']['repacked_dp4a_bn16']
        new = arm['sum_projection_p50_us']
        lines.append(f"| {run['algorithm'].upper()} / {run['layer']} | {old['cold_graph']:.3f} | {new['cold_graph']:.3f} | {arm['reduction_vs_old_pct']['cold_graph']:.2f}% | {old['warm_graph']:.3f} | {new['warm_graph']:.3f} |")
    lines += ['', '将算子节省直接乘 36 层仅能估算预算，不能当作端到端加速：独立冷条件基线之和已大于历史完整模型的 Decode 耗时。单一层或单一投影挑最快参数也不能证明稳定收益。', '',
              '顺序合并四个 split 的版本通过数值门，但四投影冷条件之和由现 DP4A 的 266.992 µs 增至 warps4 的 330.752 µs（慢 23.88%）与 warps8 的 295.936 µs（慢 10.84%）；不接入当前候选。gate/up 单项的优势是事后观察，不能代替完整模型验证。', '',
              '早期 M1 SIMT v1 使用 torch.equal，只证明所测输出数值相等，未严格区分正负零，也未做动态 Graph 输入验证；不得把 v1 的字段名当作严格位一致证据。DP4A 及后续实验补齐字节比较、参考/候选有限值，以及改变输入后单次/重复 Graph 的输出校验。', '']
    for run in result['runs']:
        if 'groupmajor' in run['run']:
            lines += ['按组连续布局的同场结果：', '', '| 实现 | 冷条件四投影 P50 之和（µs）↓ | 热条件四投影 P50 之和（µs）↓ | 字节 / 有限值 / 动态 Graph |', '|---|---:|---:|---|']
            for name, item in run['arms'].items():
                sums = item['sum_projection_p50_us']
                lines.append(f"| {name} | {sums['cold_graph']:.3f} | {sums['warm_graph']:.3f} | {'通过' if item['strict_byte_finite_dynamic_graph_verified'] else '未通过'} |")
            lines += ['', '该实验仅改变 packed W4 的物理布局为 [K/128, N, 16]，保留组求和顺序、split4、零点与缩放、激活量化、最后归约。微测额外分配每投影候选权重，未接入完整模型，未改变旧 INT8 Prefill 缓存。', '']
    if 'separate_fullmodel_fixed_evidence' in result:
        lines += ['独立完整模型固定输入证据（AWQ）：', '', '| 输入单元 | 原 HTTP P50（秒）↓ | 新 HTTP P50（秒）↓ | 降幅 | 原 Decode 单次（毫秒）↓ | 新 Decode 单次（毫秒）↓ |', '|---|---:|---:|---:|---:|---:|']
        for cell in result['separate_fullmodel_fixed_evidence']['cells']:
            lines.append(f"| {cell['cell']} | {cell['http_p50_old_s']:.6f} | {cell['http_p50_new_s']:.6f} | {cell['http_p50_reduction_pct']:.2f}% | {cell['decode_including_logits_old_ms']:.6f} | {cell['decode_including_logits_new_ms']:.6f} |")
        lines += ['', '每单元 10 次。0 / 1 分别是两图 / 九图输入，18 / 64 是固定输出长度。输入与输出 Token 一致；Decode 含各自输出层 Logits，按实际前向总次数统计。该表不是自然 EOS 导航数据，不能从中声称导航质量或 100 条导航额外收益。', '']
    lines += ['来源逐项列于同名 JSON，含原始 result 的 SHA256、源码 SHA 校验、模型权重 SHA、每投影结果及尚未完成实验。现有来源源码校验：'+str(result['source_hashes_match_current'])+'。', '']
    output.with_suffix('.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(dict(status=result['status'], runs=len(result['runs']), not_complete=result['not_complete'], source_hashes_match_current=result['source_hashes_match_current'])))


if __name__ == '__main__':
    main()
