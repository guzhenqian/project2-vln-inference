"""CPU-only final W4A8 optimization report from explicitly supplied new studies.

No GPU imports, service launch, historical edits or implicit historical-quality
reuse. By default every requested study must have completed. --allow-partial
produces an explicitly partial report and never upgrades missing evidence.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'logs/navigation_w4a8_opt_20261130'
CELLS = ('0_18', '0_64', '1_18', '1_64')
ARMS = ('w4a16', 'old_w4a8', 'candidate')
LABELS = {'w4a16': 'W4A16参照', 'old_w4a8': '原W4A8', 'candidate': '优化W4A8'}
PHASES = ('prefill_vision_ms', 'prefill_language_ms', 'prefill_model_ms',
          'decode_model_ms_per_actual_forward', 'http_total_s')


def path(value):
    value = Path(value)
    resolved = value.resolve() if value.is_absolute() else (ROOT / value).resolve()
    if not resolved.is_relative_to(ROOT) or resolved.name.lower() == 'server.md':
        raise ValueError('Expected a project-owned non-secret path')
    return resolved


def read(value):
    return json.loads(path(value).read_text(encoding='utf-8-sig'))


def sha(value):
    h = hashlib.sha256()
    with path(value).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def relative(value):
    return path(value).relative_to(ROOT).as_posix()


def percent(before, after):
    return 100.0 * (1.0 - after / before)


def finite_positive(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise AssertionError(('Nonpositive/nonfinite timing or memory', value))
    return value


def comparable_engine(engine):
    # Each arm necessarily selects its own implementation module map. The map
    # remains in evidence; only common execution settings must be identical.
    return {key:value for key,value in engine.items() if key != 'custom_module_map'}


def study(value, kind, allow_partial):
    directory = path(value)
    if directory.is_file():
        if directory.name != 'result.json':
            raise ValueError('Pass a study directory or its result.json')
        directory = directory.parent
    protocol = read(directory / 'protocol.json')
    result_path = directory / 'result.json'
    if result_path.exists():
        result = read(result_path)
    elif allow_partial and (directory / 'completed.json').exists():
        status = read(directory / 'status.json')
        failure = read(directory / 'failure.json') if (directory / 'failure.json').exists() else None
        result = dict(status='failed' if failure else status.get('status', 'partial'),
                      sessions=read(directory / 'completed.json'), comparisons=[], partial=True,
                      retained_failure=failure)
        result_path = directory / 'completed.json'
    else:
        raise ValueError('Study is not complete; no final result: ' + str(directory))
    if result.get('status') != 'complete' and not allow_partial:
        raise ValueError('Study did not complete successfully: ' + str(directory) + ': ' + str(result.get('status')))
    if kind == 'fixed':
        if set(protocol['cells']) != set(CELLS):
            raise AssertionError('Expected all four fixed-input cells')
        if result.get('protocol_sha256') and sha(directory / 'protocol.json') != result['protocol_sha256']:
            raise AssertionError('Fixed protocol SHA mismatch')
        engine = protocol['common_engine']
    else:
        if protocol['case_count'] != 20:
            raise AssertionError('This report expects the frozen same20 navigation roster')
        engine = protocol['engine']
    if (engine['prefill_interval'] != 2 or engine['distributed_executor_backend'] != 'uni'
            or engine['max_prefill_token_num'] != 3072 or engine['eager_mode'] is not False):
        raise AssertionError('Unexpected matched inprocess2/full-prefill/decode-graph configuration')
    return dict(directory=directory, protocol=protocol, result=result,
                receipt=dict(kind=kind, directory=relative(directory), status=result.get('status'),
                             result_source=relative(result_path), result_sha256=sha(result_path),
                             protocol_sha256=sha(directory / 'protocol.json'), engine=engine,
                             sessions=len(result['sessions'])))


def assert_sources(directory, row):
    verified = {}
    for name, expected in row.get('source_files_sha256', {}).items():
        actual = sha(directory / name)
        if actual != expected:
            raise AssertionError(('Fixed source evidence changed', directory, name))
        verified[name] = actual
    return verified


def install_receipt(directory, row):
    if row['session']['arm'] != 'candidate':
        return None
    file = directory / 'service/w4a8_opt_install.json'
    install = read(file)
    if install['actual_projection_count'] != 144 or install['weight_requantization'] is not False:
        raise AssertionError('Unexpected candidate preparation identity')
    if install['checkpoint_sha256'] != row['model_weights_sha256']:
        raise AssertionError('Candidate install/checkpoint mismatch')
    if sum(p['additional_resident_bytes'] for p in install['prepared_weights']) != install['additional_weight_bytes']:
        raise AssertionError('Prepared weight byte accounting mismatch')
    return dict(source=relative(file), sha256=sha(file),
                actual_projection_count=install['actual_projection_count'],
                additional_weight_bytes=install['additional_weight_bytes'],
                additional_weight_mib=install['additional_weight_bytes'] / 2**20,
                memory_before=install['memory_before'], memory_after=install['memory_after'],
                preparation_seconds=install['preparation_seconds'],
                weight_requantization=False, original_weight_tensors_retained=install['original_weight_tensors_retained'],
                layout_counts={name: sum(p['layout'] == name for p in install['prepared_weights'])
                               for name in sorted({p['layout'] for p in install['prepared_weights']})})


def normalize_fixed(loaded):
    rows = []
    for study_item in loaded:
        directory = study_item['directory']
        for session_row in study_item['result']['sessions']:
            own = directory / session_row['directory']
            expected = read(own / 'result.json')
            if expected != session_row:
                raise AssertionError('Fixed session aggregate differs from its source')
            checked = assert_sources(own, session_row)
            actual_inputs = {}
            for m in (701, 2815):
                raw = read(own / f'service/input_{m}.json')
                actual_inputs[str(m)] = {name: raw[name] for name in ('input_ids', 'pixel_values')}
            cells = {}
            for cell in CELLS:
                value = session_row['cells'][cell]
                for metric in PHASES:
                    for stat in ('p50', 'p95'):
                        finite_positive(value['metrics'][metric][stat])
                if value['n'] < 10:
                    raise AssertionError('Fewer than 10 measured fixed requests')
                cells[cell] = {name: value[name] for name in
                    ('n', 'metrics', 'actual_decode_forwards', 'decode_ms_per_actual_forward',
                     'output_sequences_identical', 'output_tokens_sha256', 'semantic_payload_sha256')}
            row = dict(study=relative(directory), source=relative(own / 'result.json'),
                       source_sha256=sha(own / 'result.json'),
                       algorithm=session_row['session']['algorithm'], arm=session_row['session']['arm'],
                       model_weights_sha256=session_row['model_weights_sha256'], engine=session_row['engine'],
                       recipe=session_row['recipe'], cells=cells, actual_input_tensors=actual_inputs,
                       sampled_whole_card_peak_mib=finite_positive(session_row['sampled_whole_card_peak_mib']),
                       memory_scope=session_row['memory_scope'],
                       telemetry_error_count=len(session_row['telemetry_errors']),
                       verified_source_files=checked, install=install_receipt(own, session_row),
                       candidate_execution_audit=session_row.get('candidate_execution_audit'),
                       measured_requests=[{key:value for key,value in request.items()
                           if key not in ('output_tokens',)} for request in session_row['measurements']])
            if row['arm'] == 'candidate' and not row['candidate_execution_audit']['passed']:
                raise AssertionError('Candidate fixed execution audit failed')
            rows.append(row)
    return rows


def fixed_comparisons(rows):
    result = []
    for candidate in rows:
        if candidate['arm'] != 'candidate':
            continue
        # Prefer within-study controls. An external control is never silently
        # selected when the caller supplies multiple repetitions/variants.
        for reference in rows:
            if (candidate['study'] != reference['study'] or candidate['algorithm'] != reference['algorithm']
                    or reference['arm'] not in ('old_w4a8', 'w4a16')):
                continue
            if (candidate['model_weights_sha256'] != reference['model_weights_sha256']
                    or comparable_engine(candidate['engine']) != comparable_engine(reference['engine'])):
                raise AssertionError('Cross-arm checkpoint/engine mismatch')
            input_equal = candidate['actual_input_tensors'] == reference['actual_input_tensors']
            if not input_equal:
                raise AssertionError('Actual token/pixel tensors differ between fixed arms')
            for cell in CELLS:
                a, b = candidate['cells'][cell], reference['cells'][cell]
                if a['semantic_payload_sha256'] != b['semantic_payload_sha256']:
                    raise AssertionError('Semantic request payload differs between fixed arms')
                reductions = {metric: {stat: percent(b['metrics'][metric][stat], a['metrics'][metric][stat])
                                       for stat in ('p50', 'p95')} for metric in PHASES}
                result.append(dict(study=candidate['study'], algorithm=candidate['algorithm'], cell=cell,
                    arm='candidate', reference_arm=reference['arm'], reductions_percent=reductions,
                    actual_input_tensors_equal=True, semantic_payload_equal=True,
                    outputs_equal=a['output_tokens_sha256'] == b['output_tokens_sha256'],
                    repeated_outputs_stable=a['output_sequences_identical'] and b['output_sequences_identical'],
                    same_recipe_equivalence_comparison=reference['arm'] == 'old_w4a8',
                    peak_memory_delta_mib=candidate['sampled_whole_card_peak_mib']-reference['sampled_whole_card_peak_mib'],
                    peak_memory_change_percent=100*(candidate['sampled_whole_card_peak_mib']/reference['sampled_whole_card_peak_mib']-1)))
    return result


def http_distributions(rows):
    """Preserve every arm/cell/request; diagnostic flags never filter results."""
    distributions, flagged = [], []
    for session in rows:
        for cell in CELLS:
            sample, tokens = map(int, cell.split('_'))
            requests = [row for row in session['measured_requests']
                        if row['sample'] == sample and row['tokens'] == tokens]
            requests.sort(key=lambda row: row['index'])
            aggregate = session['cells'][cell]
            if len(requests) != aggregate['n']:
                raise AssertionError('HTTP raw request count differs from aggregate')
            observed = [row['http_total_s'] for row in requests]
            p50 = statistics.median(observed)
            if not math.isclose(p50, aggregate['metrics']['http_total_s']['p50'], abs_tol=1e-10):
                raise AssertionError('HTTP raw median differs from reported all-request median')
            distribution = dict(study=session['study'], algorithm=session['algorithm'], arm=session['arm'], cell=cell,
                n=len(requests), p50_s=p50, p95_s=aggregate['metrics']['http_total_s']['p95'],
                min_s=min(observed), max_s=max(observed),
                requests=[dict(index=row['index'], repeat=row['repeat'], http_s=row['http_total_s']) for row in requests],
                all_requests_retained=True, excluded_requests=[])
            flags = []
            for row in requests:
                # This is a post-hoc display rule, not an acceptance criterion,
                # pre-registered filter or instruction to exclude any sample.
                if not (row['http_total_s'] >= 1.25*p50 and row['http_total_s']-p50 >= 0.2):
                    continue
                remaining = [other['http_total_s'] for other in requests if other['index'] != row['index']]
                phases = {}
                for metric in ('prefill_model_ms', 'prefill_model_host_ms', 'decode_model_ms_per_actual_forward',
                               'decode_through_logits_ms_per_actual_forward'):
                    phases[metric] = dict(request_value=row[metric], cell_p50=aggregate['metrics'][metric]['p50'])
                proof = dict(same_cell_semantic_payload=row['semantic_payload_sha256']==aggregate['semantic_payload_sha256'],
                             same_cell_output_tokens=row['output_tokens_sha256']==aggregate['output_tokens_sha256'],
                             all_repeated_cell_outputs_identical=aggregate['output_sequences_identical'],
                             execution_modes=row['execution_modes'], actual_decode_forwards=row['actual_decode_forwards'])
                receipt_source = path(session['source']).parent / f"service/w4a8_opt_execution_{row['index']:03d}.json"
                if session['arm']=='candidate':
                    receipt=read(receipt_source)
                    expected=session['candidate_execution_audit']['receipt_sha256'][f"service/w4a8_opt_execution_{row['index']:03d}.json"]
                    if sha(receipt_source)!=expected:
                        raise AssertionError('Flagged request execution receipt changed')
                    proof.update(candidate_projection_count=receipt['candidate_prefill_module_count'],
                                 old_decode_capture_projection_count=receipt['old_decode_capture_module_count'],
                                 python_projection_calls_by_route=receipt['python_projection_calls_by_route'],
                                 compile_cache_unchanged=receipt['compile_cache_unchanged'],
                                 unexpected_capture_calls=receipt['unexpected_capture_calls'],
                                 receipt_source=relative(receipt_source), receipt_sha256=expected)
                flags.append(dict(study=session['study'], algorithm=session['algorithm'], arm=session['arm'], cell=cell,
                    index=row['index'], repeat=row['repeat'], http_s=row['http_total_s'],
                    all_request_cell_p50_s=p50, all_request_cell_p95_s=distribution['p95_s'],
                    other_requests_median_s=statistics.median(remaining),
                    http_excess_vs_all_request_cell_median_s=row['http_total_s']-p50,
                    phase_observations=phases, evidence=proof,
                    attribution='Unassigned HTTP-level latency increase. Listed event intervals do not identify its cause; no CPU/IO attribution is established.'))
            distribution['diagnostic_flag_count']=len(flags)
            distributions.append(distribution)
            flagged.extend(flags)
    return distributions, flagged


def normalize_navigation(loaded):
    rows = []
    for study_item in loaded:
        directory = study_item['directory']
        for raw in study_item['result']['sessions']:
            own = directory / raw['directory']
            if read(own / 'result.json') != raw:
                raise AssertionError('Navigation session aggregate differs from source')
            if raw['case_count'] != 20:
                raise AssertionError('Navigation session did not finish exactly20 cases')
            if not math.isclose(raw['sr'], raw['success_count'] / raw['case_count'], abs_tol=1e-12):
                raise AssertionError('SR/count mismatch')
            row = dict(study=relative(directory), source=relative(own / 'result.json'),
                source_sha256=sha(own / 'result.json'), algorithm=raw['session']['algorithm'], arm=raw['session']['arm'],
                case_count=raw['case_count'], success_count=raw['success_count'], sr=raw['sr'], spl=raw['spl'],
                request_p50_s=finite_positive(raw['request_median_s']), request_p95_s=finite_positive(raw['request_p95_s']),
                sampled_whole_card_peak_mib=finite_positive(raw['sampled_whole_card_peak_mib']),
                actual_model_calls=raw['actual_model_calls'], error_count=raw['error_count'],
                passed_stability=raw['passed_stability'], memory_scope=raw['memory_scope'],
                quality_scope=raw['quality_scope'], model_weights_sha256=raw['model_weights_sha256'], engine=raw['engine'],
                trajectory_evidence=raw['trajectory_evidence'], phase_summary={key: value for key, value in raw['phase_summary'].items() if key != 'request_rows'},
                manifest_sha256=study_item['protocol']['manifest_sha256'],
                install=install_receipt(own, raw), candidate_execution_audit=raw.get('candidate_execution_audit'))
            if row['arm'] == 'candidate' and not row['candidate_execution_audit']['passed']:
                raise AssertionError('Candidate navigation execution audit failed')
            rows.append(row)
    return rows


def navigation_comparisons(rows):
    result = []
    for candidate in rows:
        if candidate['arm'] != 'candidate':
            continue
        for old in rows:
            if old['arm'] != 'old_w4a8' or old['algorithm'] != candidate['algorithm']:
                continue
            if (old['manifest_sha256'] != candidate['manifest_sha256']
                    or comparable_engine(old['engine']) != comparable_engine(candidate['engine'])
                    or old['model_weights_sha256'] != candidate['model_weights_sha256']):
                raise AssertionError('Navigation comparator identity mismatch')
            a, b = old['trajectory_evidence'], candidate['trajectory_evidence']
            if set(a) != set(b):
                raise AssertionError('Navigation case rosters differ')
            equal = {field: all(a[eid][field] == b[eid][field] for eid in a) for field in
                     ('initial_input_sha256', 'action_sequence_sha256', 'model_outputs_sha256', 'complete_semantic_trajectory_sha256')}
            if not equal['initial_input_sha256']:
                raise AssertionError('Navigation initial inputs differ')
            result.append(dict(algorithm=candidate['algorithm'], candidate_source=candidate['source'], reference_source=old['source'],
                cases=len(a), trajectory_hash_equal=equal, sr_delta_percentage_points=100*(candidate['sr']-old['sr']),
                spl_delta=candidate['spl']-old['spl'], http_p50_reduction_percent=percent(old['request_p50_s'],candidate['request_p50_s']),
                http_p95_reduction_percent=percent(old['request_p95_s'],candidate['request_p95_s']),
                peak_memory_delta_mib=candidate['sampled_whole_card_peak_mib']-old['sampled_whole_card_peak_mib']))
    return result


def operator_evidence():
    validation, micro = [], []
    for algorithm in ('awq', 'gptq'):
        file = RUN / f'independent_{algorithm}_v1/result.json'
        data = read(file)
        if data['status'] != 'complete':
            raise AssertionError('Independent arithmetic validation incomplete')
        cases = data['numerical']
        validation.append(dict(algorithm=algorithm, source=relative(file), sha256=sha(file),
            actual_checkpoint_independently_read=data['actual_checkpoint_independently_read'],
            numerical_cases=len(cases), full_layout_checks=len(data['layouts']),
            all_candidate_old_bitwise_equal=all(row['full_candidate_vs_old_exact'] for row in cases),
            max_candidate_vs_cpu_reference_relative_l2=max(row['candidate']['relative_l2'] for row in cases),
            all_cpu_activation_integer_scale_exact=all(row['activation']['integer_bytes_exact'] and row['activation']['scales_exact'] for row in cases)))
        file = RUN / f'micro_{algorithm}_v1/result.json'
        data = read(file)
        if data['status'] != 'complete':
            raise AssertionError('Operator confirmation incomplete')
        micro.append(dict(algorithm=algorithm, source=relative(file), sha256=sha(file),
            confirmation=[{key: value for key, value in row.items() if key in
                ('projection','m','k','n','config','numeric','timings','components')} for row in data['confirmation']],
            scope=data['scope']))
    file = ROOT / 'reports/navigation_w4a8_kernel_diagnosis_20261130.json'
    diagnosis = read(file)
    return dict(independent_validation=validation, total_independent_numerical_cases=sum(row['numerical_cases'] for row in validation),
        operator_confirmation=micro, diagnosis_source=relative(file), diagnosis_sha256=sha(file),
        same_configuration_layout_screen=diagnosis['same_configuration_layout_screen'],
        profiling=diagnosis['profiling'], resource_examples=diagnosis['compiled_resource_examples'],
        diagnosis_conclusions=diagnosis['conclusions'], diagnosis_limits=diagnosis['limits'])


def fmt(value, places=3):
    return '未测' if value is None else f'{value:.{places}f}'


def pair(value, places=2):
    return fmt(value['p50'], places) + ' / ' + fmt(value['p95'], places)


def markdown(result):
    fixed_rows, nav_rows = result['fixed_sessions'], result['navigation_sessions']
    lines = ['# W4A8 Prefill 优化结果与原因分析', '',
             f"报告时间（UTC）：{result['created_utc']}。数据状态：{result['data_status']}。", '',
             '本轮目标：在同 checkpoint、同输入和统一执行配置下，验证 W4A8 的 Prefill 能否快于原 W4A8 与 W4A16。历史结果不覆盖、不混入本轮。', '',
             '## 结果判断', '']
    if not result['primary_nine_image_comparisons']:
        lines += ['缺少完整同场参照，尚不能判断九图 Prefill 是否快于 W4A16。', '']
    for row in result['primary_nine_image_comparisons']:
        gain = row['reductions_percent']
        label = LABELS[row['reference_arm']]
        verdict = '观察到更快' if gain['prefill_model_ms']['p50'] > 0 else '尚未更快'
        lines += [f"- `{row['study']}`，{row['algorithm'].upper()}，九图/18输出：模型 Prefill P50 相对{label}{verdict}，耗时降幅 {gain['prefill_model_ms']['p50']:.2f}%；语言 Prefill 降幅 {gain['prefill_language_ms']['p50']:.2f}%；完整 HTTP P50/P95 降幅 {gain['http_total_s']['p50']:.2f}% / {gain['http_total_s']['p95']:.2f}%。"]
    lines += ['', '这些是本轮观察值，不是 GPU 理论上限或统计质量等价证明。Prefill 已加快也不自动意味着整个请求同幅加快，候选 decode 路径维持原 W4A8。', '',
              '## 固定输入四格对照', '',
              '两图/九图对应701/2815输入 Token，输出强制18/64 Token；每格至少2次预热、10次正式请求。SR/SPL不适用于固定请求，下方另列同20条导航结果。', '',
              '分段字段均给出 P50 / P95。Prefill总计直接读取模型计时，包括视觉与语言；不能把分段中位数相加。Decode单位为每个实际前向，非每个返回Token。显存列是整个session的采样峰值，并非该格独立峰值。', '']
    for study_id in sorted({row['study'] for row in fixed_rows}):
        lines += [f'数据来源：`{study_id}`', '']
        for cell in CELLS:
            title = ('两图/701输入' if cell.startswith('0') else '九图/2815输入') + f"，{cell.split('_')[1]}输出"
            lines += [f'### {title}', '',
                      '| 方案 | 视觉P50/P95 ms | 语言Prefill P50/P95 ms | 模型Prefill P50/P95 ms | Decode P50/P95 ms/次 | HTTP P50/P95 s | Session峰值 MiB |',
                      '|---|---:|---:|---:|---:|---:|---:|']
            for row in fixed_rows:
                if row['study'] != study_id:
                    continue
                metrics = row['cells'][cell]['metrics']
                lines.append(f"| {row['algorithm'].upper()} {LABELS[row['arm']]} | " + ' | '.join(
                    pair(metrics[name], 3 if name == 'http_total_s' else 2) for name in PHASES)
                    + f" | {row['sampled_whole_card_peak_mib']:.0f} |")
            lines += ['']
    lines += ['## HTTP原始分布与长尾观察', '',
              '首次研究与反向复测按study分别展示，全部arm、全部cell使用同样口径。没有删除异常请求，也不把重复研究合并成更好看的P95；主表P50/P95仍包含全部正式请求。下表样本按请求index顺序列出，单位秒。', '',
              '| Study / 方案 / Cell | P50 | P95 | 最大值 | 全部原始HTTP样本（index:秒） |',
              '|---|---:|---:|---:|---|']
    for row in result['http_distributions']:
        samples=', '.join(f"{r['index']}:{r['http_s']:.4f}" for r in row['requests'])
        lines.append(f"| {Path(row['study']).name} / {row['algorithm'].upper()} {LABELS[row['arm']]} / {row['cell']} | {row['p50_s']:.4f} | {row['p95_s']:.4f} | {row['max_s']:.4f} | {samples} |")
    lines += ['', '诊断标记采用统一的事后展示规则：HTTP≥同格中位数1.25倍，且至少高0.2秒。这不是预注册剔除规则或统计显著性检验，标记请求仍保留在所有正式统计中。', '',
              '| Study / 方案 / Cell / index | HTTP s | 同格全部P50 s | 其余请求中位数 s | 模型Prefill：本次/同格P50 ms | Decode至logits：本次/同格P50 ms·前向⁻¹ |',
              '|---|---:|---:|---:|---:|---:|']
    for row in result['http_tail_diagnostics']:
        pre=row['phase_observations']['prefill_model_ms']
        dec=row['phase_observations']['decode_through_logits_ms_per_actual_forward']
        lines.append(f"| {Path(row['study']).name} / {row['algorithm'].upper()} {LABELS[row['arm']]} / {row['cell']} / {row['index']} | {row['http_s']:.4f} | {row['all_request_cell_p50_s']:.4f} | {row['other_requests_median_s']:.4f} | {pre['request_value']:.2f}/{pre['cell_p50']:.2f} | {dec['request_value']:.2f}/{dec['cell_p50']:.2f} |")
    if not result['http_tail_diagnostics']:
        lines.append('| 本轮未触发上述展示规则 | — | — | — | — | — |')
    lines += ['', 'HTTP延长与已测模型/输出头区间应分别判断。即使事件计时没有同比拉长，也只能记录“尚未归属的HTTP时间增加”；现有证据不能确定归因于CPU、IO、日志或其他具体环节。事件区间的边界不同、含尾部计算，不能用HTTP减去分段中位数得出精确CPU开销。', '',
              '长尾不预设为candidate独有。原W4A8或W4A16若同样出现延迟波动，也完整保留；判断尾延迟收益时必须分别比较candidate对旧W4A8及对W4A16的P95。反向复测用于观察是否复现，不用于覆盖首次异常。', '']
    lines += ['## 同20条导航验证', '',
              '本表只读取本轮导航；W4A16若未做同20条质量测试，明确留空，不借用历史100条的SR/SPL。正式请求延迟排除shape smoke、评测预热与尾请求。不同轨迹会改变后续输入，固定输入表用于纯时延比较。', '',
              '| 方案 | 案例/成功 | SR | SPL | 单步P50 s | 单步P95 s | 峰值 MiB | 错误数 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    algorithms = sorted({row['algorithm'] for row in fixed_rows} | {row['algorithm'] for row in nav_rows})
    for algorithm in algorithms:
        for arm in ARMS:
            matched = [row for row in nav_rows if row['algorithm'] == algorithm and row['arm'] == arm]
            if not matched:
                lines.append(f"| {algorithm.upper()} {LABELS[arm]} | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 | 未测 |")
            for row in matched:
                lines.append(f"| {algorithm.upper()} {LABELS[arm]} | {row['case_count']} / {row['success_count']} | {100*row['sr']:.2f}% | {row['spl']:.4f} | {row['request_p50_s']:.3f} | {row['request_p95_s']:.3f} | {row['sampled_whole_card_peak_mib']:.0f} | {row['error_count']} |")
    lines += ['']
    for row in result['navigation_comparisons']:
        eq = row['trajectory_hash_equal']
        lines.append(f"- {row['algorithm'].upper()}：同{row['cases']}案例初始输入一致={eq['initial_input_sha256']}；完整语义轨迹一致={eq['complete_semantic_trajectory_sha256']}；SR变化{row['sr_delta_percentage_points']:+.2f}个百分点，SPL变化{row['spl_delta']:+.4f}。")
    lines += ['', '20条是本次描述性验证，不等于证明100条或未见场景质量无损。', '',
              '## 显存代价与执行配置', '',
              '优化在启动时把原W4减零点后的整数精确展开为INT8，使用NK物理布局；原W4 checkpoint、group128 scale及A8激活量化规则不变，原packed权重保留供decode。GPU额外表示不能冒充仍然只有W4常驻存储。', '',
              '| 固定测速Session | 实际新增权重 MiB | 启动后allocator已分配 MiB | 启动阶段allocator历史峰值 MiB | Session整卡采样峰值 MiB |',
              '|---|---:|---:|---:|---:|']
    for row in fixed_rows:
        install = row['install']
        if install:
            after = install['memory_after']
            lines.append(f"| {row['algorithm'].upper()} 优化W4A8 | {install['additional_weight_mib']:.0f} | {after['allocated_bytes']/2**20:.1f} | {after['max_allocated_bytes']/2**20:.1f} | {row['sampled_whole_card_peak_mib']:.0f} |")
    lines += ['', '新增权重通常为3465MiB，由144个实际准备记录求和；它不是整卡峰值增量。整卡峰值按约200ms采样，包含桌面占用；固定测速从服务就绪后采样，不能覆盖全部启动瞬时峰值。allocator峰值与整卡采样属于不同口径，不能混算。', '',
              '所有本轮参照统一inprocess/UniExecutor、prefill_interval=2、batch/TP/DP=1、完整Prefill3072、session4096、KV64×64、decode CUDA Graph；没有Token压缩。不能把本轮与历史interval16或不同执行配置的绝对秒数直接相减后全部记为内核收益。', '',
              '## 为什么原W4A8慢，以及本次改变了什么', '',
              '候选仍逐K128做INT32部分和→FP32→分组scale→累加。保留这段算法仍能加速，说明此前仅凭源码把分组缩放断言为主要瓶颈不够准确。', '',
              '同launch配置的四布局筛选支持运行时解包路径和物理布局/生成的数据流是重要因素：启动期预展开减少热路径解包，KN→NK进一步改善效率。筛选差值不是独立解包成本；硬件级归因仍受profiling限制。', '']
    diag = result['operator_evidence']
    gate = [r for r in diag['same_configuration_layout_screen'] if r['algorithm']=='awq' and r['m']==2815
            and r['projection']=='gate_up' and r['configuration']=='original_tile']
    if gate:
        layouts = gate[0]['layouts']
        lines.append('AWQ Gate/Up、M2815、相同BM64/BN128配置下：' + ' → '.join(
            f"{name} {layouts[name]['p50_ms']:.3f}ms" for name in ('packed','expanded_kn','expanded_nk'))
            + f"；重打包W4 NK为{layouts['repacked_nk']['p50_ms']:.3f}ms。")
    total = diag['total_independent_numerical_cases']
    bitwise = all(row['all_candidate_old_bitwise_equal'] for row in diag['independent_validation'])
    lines += ['', f"AWQ/GPTQ共{total}个独立数值案例，实际checkpoint读取、完整布局无损检查、CPU激活字节/scale比较、抽样CPU INT64点积＋FP64缩放均完成；候选与旧W4A8全部逐位一致={bitwise}。这些数值检查不替代导航质量。", '',
              'Nsight Compute报告设备错误；Nsight Systems虽然采集进程完成，导出的SQLite没有CUDA kernel activity，不能报告GPU kernel时间或利用率。编译资源示例旧版255/候选248 registers、两者spills=0，不能当成occupancy测量。速度证据来自CUDA event与HTTP计时。', '',
              '## 证据索引', '',
              '- `reports/navigation_w4a8_kernel_diagnosis_20261130.json/.md`：布局消融、算子交错确认与profiling限制。',
              '- 本报告同名JSON：全部输入研究SHA、固定四格、同20导航、实际显存记录和比较计算。',
              '- 原始study目录保留逐请求计时、输入/输出SHA、执行覆盖、GPU采样、轨迹及启动内存记录。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed-study', nargs='+', action='extend', type=Path, required=True)
    parser.add_argument('--navigation-study', nargs='+', action='extend', type=Path, default=[])
    parser.add_argument('--output-prefix', type=Path, default=Path('reports/navigation_w4a8_optimization_20261130'))
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    prefix = path(args.output_prefix)
    if not prefix.is_relative_to(ROOT / 'reports'):
        raise ValueError('Output prefix must be within reports')
    fixed_studies = [study(value, 'fixed', args.allow_partial) for value in args.fixed_study]
    nav_studies = [study(value, 'navigation', args.allow_partial) for value in args.navigation_study]
    fixed_rows, nav_rows = normalize_fixed(fixed_studies), normalize_navigation(nav_studies)
    comparisons = fixed_comparisons(fixed_rows)
    distributions, tail_diagnostics = http_distributions(fixed_rows)
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), report_script_sha256=sha(Path(__file__)),
        data_status='complete_requested_studies' if all(s['result'].get('status')=='complete' for s in fixed_studies+nav_studies) else 'PARTIAL_DO_NOT_CLAIM_COMPLETION',
        study_receipts=[s['receipt'] for s in fixed_studies+nav_studies],
        fixed_sessions=fixed_rows, fixed_comparisons=comparisons,
        http_distributions=distributions, http_tail_diagnostics=tail_diagnostics,
        http_tail_rule='Post-hoc display only: >=1.25x same-cell all-request median and >=0.2s excess; zero exclusions; each study remains separate.',
        primary_nine_image_comparisons=[row for row in comparisons if row['cell']=='1_18'],
        navigation_sessions=nav_rows, navigation_comparisons=navigation_comparisons(nav_rows),
        operator_evidence=operator_evidence(),
        limits=['Fixed input cannot supply SR/SPL.',
                'New same20 navigation is separate from historical100; W4A16 navigation quality is NA if absent.',
                'Each fixed arm has session-level whole-card sampled memory, not per-cell or true instantaneous peak.',
                'Old and candidate W4A8 share quantization arithmetic; W4A16 differs in activation precision.',
                'This report does not turn successful operator checks into fullmodel or navigation proof.',
                'No hardware utilization, bandwidth-saturation or stall claims are supported by failed profiling.'])
    eq = [row for row in comparisons if row['same_recipe_equivalence_comparison']]
    result['fixed_same_recipe_output_gate'] = (all(row['outputs_equal'] and row['repeated_outputs_stable'] for row in eq) if eq else None)
    result['all_requested_studies_complete'] = all(s['result'].get('status')=='complete' for s in fixed_studies+nav_studies)
    result['navigation_evaluated'] = bool(nav_rows)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    prefix.with_suffix('.md').write_text(markdown(result)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='report_written', data_status=result['data_status'],
                         fixed_sessions=len(fixed_rows), navigation_sessions=len(nav_rows),
                         json=relative(prefix.with_suffix('.json')), markdown=relative(prefix.with_suffix('.md'))), ensure_ascii=False))


if __name__ == '__main__':
    main()
