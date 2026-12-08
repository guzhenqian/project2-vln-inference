"""CPU-only raw-evidence audit of the frozen November 30 W4A8 same20 cohort.

No GPU imports, service launches, or changes to historical artifacts.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

from navigation_precision_quality import verify_step

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'logs/navigation_w4a8_opt_20261130/navigation20_v1'
OLD_MANIFEST = ROOT/'data/baseline/navigation_repair_20261112'
NEW_MANIFEST = ROOT/'data/baseline/navigation_quant_20261201'
POLICY_KEYS = ('temperature', 'top_p', 'max_tokens', 'seed', 'max_episode_steps',
    'success_distance_m', 'step_size_m', 'turn_deg', 'rgb_hw', 'camera_height_m',
    'hfov_deg', 'model_inputs', 'output_actions', 'action_parser', 'dataset_path',
    'split', 'author_policy_sha256', 'source_annotation_sha256')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def sha_object(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == value, 'Existing generated manifest differs: '+str(path)
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def distribution(values):
    values = sorted(values)
    assert values and all(math.isfinite(v) and v >= 0 for v in values)
    index = (len(values)-1)*.95
    lo, hi = math.floor(index), math.ceil(index)
    return dict(n=len(values), p50=statistics.median(values),
        p95=values[lo]+(values[hi]-values[lo])*(index-lo), min=values[0], max=values[-1])


def manifests():
    original, subset, remainder, selection = [read(OLD_MANIFEST/name) for name in
        ('original100.json', 'subset20.json', 'remaining80.json', 'manifest.json')]
    ids = dict(zip(original['episodes'], original['trajectory_ids']))
    assert len(ids) == len(original['episodes']) == 100
    assert len(subset['episodes']) == 20 and len(set(subset['episodes'])) == 20
    expected80 = [eid for eid in original['episodes'] if eid not in subset['episodes']]
    assert remainder['episodes'] == expected80 and len(expected80) == 80
    assert not set(subset['episodes']) & set(expected80)
    for value in (subset, remainder):
        assert value['trajectory_ids'] == [ids[eid] for eid in value['episodes']]
        assert all(value[k] == original[k] for k in POLICY_KEYS)
    assert selection['outcome_data_used'] is False
    for algorithm in ('awq', 'gptq'):
        path = ROOT/f'reports/navigation_repair_20261114_continuation_{algorithm}_w4a8_100.json'
        historical = read(path)
        assert [(r['episode_id'], r['trajectory_id']) for r in historical['episodes']] == list(ids.items())
    generated = []
    for source_name, target_name, scope in (
        ('original100.json', 'same100.json', 'Frozen historical development100; new-system precision comparison 20261201'),
        ('remaining80.json', 'extension80.json', 'Exact complement of the reused frozen20; same100 extension 20261201')):
        value = dict(read(OLD_MANIFEST/source_name))
        value.update(version='navigation_quant_20261201', scope=scope,
            selection='Unchanged historical original100 membership; no success filtering. Retain original100 relative order.',
            source_manifest=relative(OLD_MANIFEST/source_name),
            source_manifest_sha256=digest(OLD_MANIFEST/source_name),
            reused20_manifest=relative(OLD_MANIFEST/'subset20.json'),
            reused20_manifest_sha256=digest(OLD_MANIFEST/'subset20.json'))
        write_new(NEW_MANIFEST/target_name, value)
        generated.append(dict(path=relative(NEW_MANIFEST/target_name), sha256=digest(NEW_MANIFEST/target_name), case_count=len(value['episodes'])))
    return original, subset, remainder, generated


def trajectory(rows):
    first = rows[0]
    assert first['model_called']
    initial = dict(request_text=first['request_text'], request_image_sha256=first['request_image_sha256'],
        image_count=first['image_count'], prompt_tokens=first['usage']['prompt_tokens'])
    semantic = [{key:r.get(key) for key in ('step','action','raw','error','model_called','finish_reason',
        'usage','request_text','request_image_sha256','image_count','before','after','metrics')} for r in rows]
    return dict(initial_input=initial, initial_input_sha256=sha_object(initial),
        action_sequence_sha256=sha_object([r['action'] for r in rows]),
        model_outputs_sha256=sha_object([r['raw'] for r in rows if r['model_called']]),
        complete_semantic_trajectory_sha256=sha_object(semantic),
        primitive_actions=len(rows), model_requests=sum(r['model_called'] for r in rows))


def audit_session(directory, subset, weights):
    result, launch = read(directory/'result.json'), read(directory/'service/launch.json')
    service, navigation = directory/'service', directory/'navigation'
    summary, manifest = read(navigation/'summary.json'), read(navigation/'manifest.json')
    assert result['status'] == summary['status'] == 'complete'
    assert manifest['episodes'] == subset['episodes']
    assert manifest['trajectory_ids'] == subset['trajectory_ids']
    assert read(directory/'case_manifest.json')['episodes'] == subset['episodes']
    assert all(manifest[key] == subset[key] for key in POLICY_KEYS)
    assert digest(navigation/'manifest.json') == result['manifest_sha256']
    effective = read(service/'effective_inprocess_engine.json')
    assert effective['native_engine_observed']
    assert effective['executor_class'].endswith('.UniExecutor')
    assert effective['engine_class'] == 'lmdeploy.pytorch.engine.engine.Engine'
    engine = effective['effective_engine_config']
    required = dict(dtype='float16', tp=1, dp=1, session_len=4096, max_batch_size=1,
        max_prefill_token_num=3072, num_gpu_blocks=64, block_size=64, prefill_interval=2,
        eager_mode=False, enable_prefix_caching=False, enable_microbatch=False,
        quant_policy=0, distributed_executor_backend='uni', enable_mp_engine=False)
    assert all(engine[key] == value for key,value in required.items())
    assert launch['engine']['enable_mp_engine'] is True
    assert engine == result['fixed_evidence_binding']['effective_engine']
    recipe = launch['recipe']
    assert recipe['weight_bits'] == 4 and recipe['activation_bits'] == 8
    assert recipe['activation_recipe'] == 'dynamic_per_token_symmetric_maxabs_narrow_range'
    assert recipe['checkpoint_unchanged'] and recipe['decode_arm'] == 'old_w4a8'
    model = ROOT/recipe['model']
    if recipe['method'] not in weights:
        weights[recipe['method']] = dict(weights_sha256=digest(model/'model.safetensors'),
            config_sha256=digest(model/'config.json'), model=relative(model))
    model_hash = weights[recipe['method']]
    assert model_hash['weights_sha256'] == launch['model_weights_sha256'] == result['model_weights_sha256']
    assert model_hash['config_sha256'] == launch['model_config_sha256']
    assert result['source_sha256'] == launch['sources_sha256']
    for name, expected in launch['sources_sha256'].items():
        assert digest(ROOT/'checks'/name) == expected, 'Current frozen source mismatch: '+name
    native = read(service/'execution_audit.json')
    assert native['first_native_forward_verified'] and native['native_awq_receipt']['verified']
    assert native['native_awq_receipt']['module_count'] == 144
    assert native['native_awq_receipt']['loaded_quantized_tensor_count'] == 756
    assert read(service/'startup_graph_capture.json')['actual_capture_observed']
    binding = result['fixed_evidence_binding']
    fixed_study = ROOT/binding['study']
    assert read(fixed_study/'status.json')['status'] == read(fixed_study/'result.json')['status'] == 'complete'
    assert digest(fixed_study/'result.json') == binding['result_sha256']
    assert digest(fixed_study/'protocol.json') == binding['protocol_sha256']
    assert digest(fixed_study/binding['fixed_session']/'result.json') == binding['fixed_session_result_sha256']
    index = 4
    assert result['timing_navigation_first_actual_request'] == index
    assert len(read(navigation/'warmups.json')) == 2
    for row in read(navigation/'warmups.json'):
        assert not verify_step(row)
    requests, episodes, trajectories, raw_hashes, error_counts = [], [], {}, {}, Counter()
    identities = dict(zip(subset['episodes'], subset['trajectory_ids']))
    for ep in summary['episodes']:
        eid = str(ep['episode_id'])
        assert str(ep['trajectory_id']) == identities[eid]
        path = navigation/f'episode_{eid}'/'steps.jsonl'
        raw_hashes[relative(path)] = digest(path)
        assert raw_hashes[relative(path)] == result['step_files_sha256'][relative(path)]
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        assert len(rows) == ep['steps'] and all(row['step'] == i for i,row in enumerate(rows))
        for row in rows:
            error = verify_step(row)
            if error:
                error_counts[error] += 1
            if not row['model_called']:
                continue
            timing_path = service/f'timing_{index:03d}.json'
            timing = read(timing_path)
            assert timing['index'] == index
            prefill, decodes = timing['steps'][0], timing['steps'][1:]
            assert prefill['phase'] == 'prefill' and prefill['rows'] == row['usage']['prompt_tokens'] <= 3072
            assert decodes and all(s['phase'] == 'decode' and s['rows'] == 1 and s['execution_mode'] == 'replay' for s in decodes)
            assert len(timing['steps']) >= row['usage']['completion_tokens']
            request = dict(index=index, episode_id=eid, step=row['step'], http_s=row['model_request_s'],
                prompt_tokens=row['usage']['prompt_tokens'], completion_tokens=row['usage']['completion_tokens'],
                vision_ms=prefill['timers']['vision']['cuda_interval_ms'],
                language_prefill_ms=prefill['timers']['language']['cuda_interval_ms'],
                model_prefill_ms=prefill['timers']['model']['cuda_interval_ms'],
                decode_forwards=len(decodes), decode_total_ms=sum(s['timers']['model']['cuda_interval_ms'] for s in decodes),
                timing_source=relative(timing_path), timing_sha256=digest(timing_path))
            if launch['arm'] == 'candidate':
                receipt_path = service/f'w4a8_opt_execution_{index:03d}.json'
                receipt = read(receipt_path)
                assert receipt['index'] == index and receipt['candidate_prefill_module_count'] == 144
                assert receipt['old_decode_capture_module_count'] == 144
                assert receipt['python_projection_calls_by_route'].get('candidate_prefill') == 144
                assert not receipt['python_projection_calls_by_route'].get('old_prefill_fallback', 0)
                assert receipt['prefill_rows'] == [prefill['rows']]
                assert not receipt['unexpected_capture_calls'] and receipt['compile_cache_unchanged']
                request['candidate_receipt_sha256'] = digest(receipt_path)
            requests.append(request)
            index += 1
        last = rows[-1]
        success = int(last['action'] == 'STOP' and ep['terminal_stop_source'] == 'model' and not last.get('error') and ep['metrics']['distance_to_goal'] < 3)
        spl = success*ep['start_distance_m']/max(ep['start_distance_m'], ep['path_length_m'])
        assert math.isclose(spl, ep['metrics']['spl'], abs_tol=1e-5)
        episodes.append(dict(episode_id=eid, trajectory_id=identities[eid], success=success, spl=spl,
            steps=len(rows), actual_model_calls=sum(r['model_called'] for r in rows),
            errors=sum(bool(r.get('error')) for r in rows),
            collisions=sum(bool(r['metrics']['collisions']['is_collision']) for r in rows),
            terminal_stop_source=ep['terminal_stop_source']))
        trajectories[eid] = trajectory(rows)
    assert episodes == result['episodes'] and trajectories == result['trajectory_evidence']
    assert index == result['timing_end_exclusive']
    assert dict(error_counts) == result['quality_errors'] and sum(error_counts.values()) == result['error_count'] == 0
    http = distribution([r['http_s'] for r in requests])
    memory_path = navigation/'gpu_samples.csv'
    memory_rows = [line.split(',') for line in memory_path.read_text(encoding='utf-8').splitlines() if len(line.split(',')) >= 3]
    memory = [float(row[1]) for row in memory_rows]
    assert digest(memory_path) == result['gpu_samples_sha256']
    peak = max(memory)
    assert http['p50'] == result['request_median_s'] and http['p95'] == result['request_p95_s']
    assert sum(r['http_s'] for r in requests) == result['request_total_s']
    assert peak == result['sampled_whole_card_peak_mib']
    assert len(requests) == result['actual_model_calls']
    actual_forwards = sum(r['decode_forwards'] for r in requests)
    decode_mean = sum(r['decode_total_ms'] for r in requests)/actual_forwards
    assert actual_forwards == result['stage_summary']['actual_decode_forwards']
    assert decode_mean == result['stage_summary']['decode_ms_per_actual_forward']
    installation = None
    if launch['arm'] == 'candidate':
        installation = read(service/'w4a8_opt_install.json')
        selection_path = ROOT/result['session']['selection']
        assert digest(selection_path) == installation['selection_sha256'] == launch['selection_sha256'] == result['session']['selection_sha256']
        assert installation['additional_weight_bytes'] == 3633315840
        assert installation['original_weight_tensors_retained'] and not installation['weight_requantization']
        assert installation['actual_projection_count'] == 144
        assert installation['kernel_sha256'] == digest(ROOT/'checks/navigation_w4a8_opt_kernels_20261130.py')
    return dict(status='accepted_for_same100_reuse', source=relative(directory/'result.json'),
        result_sha256=digest(directory/'result.json'), session=result['session'],
        case_count=len(episodes), success_count=sum(e['success'] for e in episodes),
        sr=sum(e['success'] for e in episodes)/len(episodes), spl=sum(e['spl'] for e in episodes)/len(episodes),
        http_s=http, actual_requests=len(requests), actual_decode_forwards=actual_forwards,
        completion_tokens=sum(r['completion_tokens'] for r in requests), decode_ms_per_actual_forward=decode_mean,
        phase_ms={k:distribution([r[k] for r in requests]) for k in ('vision_ms','language_prefill_ms','model_prefill_ms')},
        memory=dict(sampled_whole_card_peak_mib=peak, source=relative(memory_path), sha256=digest(memory_path),
            samples=len(memory), first_sample=memory_rows[0][0], last_sample=memory_rows[-1][0], target_interval_ms=200,
            scope=result['memory_scope']), additional_int8_weight_cache_mib=3465 if installation else 0,
        effective_engine=engine, requested_mp_engine=launch['engine']['enable_mp_engine'],
        model_hashes=model_hash, recipe=recipe, source_sha256=launch['sources_sha256'],
        fixed_evidence_binding=binding, episodes=episodes, trajectories=trajectories,
        step_files_sha256=raw_hashes, raw_request_rows=requests)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifests-only', action='store_true')
    args = parser.parse_args()
    original, subset, remainder, generated = manifests()
    if args.manifests_only:
        print(json.dumps(generated, ensure_ascii=False))
        return
    protocol = read(STUDY/'protocol.json')
    assert digest(OLD_MANIFEST/'subset20.json') == protocol['manifest_sha256']
    assert read(STUDY/'original_manifest.json') == subset
    frozen_sources = {}
    for name, expected in protocol['source_sha256'].items():
        assert digest(ROOT/name) == expected, 'Frozen controller/runtime source changed: '+name
        snapshot = STUDY/'source_snapshot'/name
        assert digest(snapshot) == expected, 'Snapshot changed: '+str(snapshot)
        frozen_sources[name] = expected
    weights = {}
    sessions = []
    for number, session in enumerate(protocol['sessions']):
        directory = STUDY/f"{number:02d}_{session['label']}"
        audited = audit_session(directory, subset, weights)
        assert audited['session'] == session
        sessions.append(audited)
        frozen_sources.update({'checks/'+name:sha for name,sha in audited['source_sha256'].items()})
        print(session['label'], 'accepted', audited['actual_requests'], 'requests', flush=True)
    pairs = []
    for algorithm in ('awq', 'gptq'):
        a, b = [s for s in sessions if s['session']['algorithm'] == algorithm]
        fields = ('initial_input_sha256','action_sequence_sha256','model_outputs_sha256','complete_semantic_trajectory_sha256')
        equality = {eid:{k:a['trajectories'][eid][k] == b['trajectories'][eid][k] for k in fields} for eid in subset['episodes']}
        assert all(all(row.values()) for row in equality.values())
        pairs.append(dict(algorithm=algorithm, case_count=20, all_initial_inputs_actions_outputs_semantic_trajectories_equal=True, per_case=equality))
    result = dict(status='passed', created_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=digest(Path(__file__)), historical_source=relative(STUDY),
        historical_result_sha256=digest(STUDY/'result.json'), historical_protocol_sha256=digest(STUDY/'protocol.json'),
        manifests=generated, reuse_cases=subset['episodes'], rerun_cases=remainder['episodes'],
        same100_cases=original['episodes'], reused_evaluations=80, newly_required_evaluations=320,
        identity_coverage=dict(same100=100, reuse20=20, extension80=80, overlap=0),
        frozen_sources_sha256=frozen_sources, frozen_weights=weights,
        policy={k:subset[k] for k in POLICY_KEYS}, sessions=sessions, comparisons=pairs,
        restrictions=['Only November 30 same20 results are accepted for this four-arm experiment.',
            'Historical same100 quality identifies membership only; old-system timing is not reused.',
            'Merge original raw requests before computing P50/P95; do not average batch quantiles.',
            'The candidate retains W4 checkpoint and A8 rules, plus 3465 MiB resident INT8 execution cache.',
            '100-case output/trajectory equality must be checked after extension; no advance equality claim.',
            'The 100 cases are a development subset, not an independent final test set.'])
    report = ROOT/'reports/navigation_w4a8_reuse_audit_20261201.json'
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = ['# W4A8 四组20条复用审计（2026-12-01）', '',
        '审计通过：四组各20条可复用；各自补齐同一固定100名单中不重叠的80条，共新增320次案例评估。旧系统100条只用于身份核验，不复用旧时延。', '',
        '| 配置 | 成功/案例 | SR | SPL | 原始HTTP P50/P95（秒） | 整卡峰值MiB | 请求数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s in sessions:
        lines.append(f"| {s['session']['label']} | {s['success_count']}/{s['case_count']} | {s['sr']:.0%} | {s['spl']:.4f} | {s['http_s']['p50']:.6f}/{s['http_s']['p95']:.6f} | {s['memory']['sampled_whole_card_peak_mib']:.0f} | {s['actual_requests']} |")
    lines += ['', '已从原始steps.jsonl、timing文件和整卡采样CSV重算质量、真实请求分位数、分阶段GPU事件计时、实际Decode前向次数；逐请求和逐案例证据在同名JSON。已核对服务/控制器快照和当前文件SHA、模型权重与配置SHA、候选表SHA、原固定输入完成凭据。', '',
        'effective receipt确认实际为进程内Engine＋UniExecutor、prefill_interval=2、完整Prefill 3072、session_len=4096、batch/TP/DP=1、FP16 KV 64×64、Decode CUDA Graph、无前缀缓存及Token压缩。launch请求enable_mp_engine=True，运行时有效值为False。', '',
        '自然EOS策略保持temperature=0.3、top_p=0.95、max_tokens=512、seed=7、400步预算，原作者图像历史与动作解析规则保持原SHA。', '',
        '两种权重各自原版/优化版的20条初始输入、动作、模型输出及完整语义轨迹全部一致；100条须补齐后重新核验。优化版保留W4数值与A8规则，额外3465 MiB常驻INT8执行缓存，仅替换Prefill线性层路径，Decode沿用原W4A8。', '',
        'HTTP统计仅含实际导航模型请求，排除预热和动作队列零秒。整卡显存采样窗口为评测器生命周期，包含其两次预热与环境初始化，排除模型启动、显式形状预热和最终flush。每批窗口及原始CSV保留；合并时用原始有效请求重算分位数。视觉/语言/模型Prefill是各自CUDA事件区间，模型Prefill并非前两项中位数之和；Decode按实际前向数加权，不能用返回Token数替代。', '',
        '冻结文件全集及SHA见JSON的frozen_sources_sha256；新控制器只能扩展名单、恢复和汇总，不修改冻结服务、量化内核、候选表或导航策略。名单文件：data/baseline/navigation_quant_20261201/same100.json、extension80.json。100条属于既有开发案例。', '']
    report.with_suffix('.md').write_text('\n'.join(lines), encoding='utf-8')
    print(relative(report), 'passed', flush=True)


if __name__ == '__main__':
    main()
