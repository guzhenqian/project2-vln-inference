"""Frozen repaired W4A4/W8A16 with the accepted generic inprocess system.

No new quantization mathematics, search, token compression or INT8 weight cache.
Imports of the GPU framework occur only inside main(), after argument checking.
"""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('awq_w4a4', 'awq_w8a16', 'gptq_w4a4', 'gptq_w8a16')
ENGINE = dict(dtype='float16', tp=1, dp=1, session_len=4096, max_batch_size=1,
    max_prefill_token_num=3072, num_gpu_blocks=64, block_size=64,
    prefill_interval=2, eager_mode=False, enable_prefix_caching=False,
    enable_microbatch=False, quant_policy=0, distributed_executor_backend='uni')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def legacy_binding(group):
    assert group in GROUPS
    path = ROOT/f'reports/navigation_repair_20261114_continuation_{group}_100.json'
    report = read(path)
    final = read(ROOT/'reports/navigation_repair_final_20261116.json')
    assert final['all_nine_100_complete']
    assert len([r for r in final['table'] if r['group'] == group and r['status'] == 'complete_100']) == 1
    assert report['status'] == 'complete' and report['case_count'] == 100
    launch = report['runtime_contract']['launch']
    assert launch['group'] == group
    for name, expected in launch['sources_sha256'].items():
        assert digest(ROOT/'checks'/name) == expected, 'Frozen quantization source changed: '+name
    config = launch['recipe']
    assert (config['weight_bits'], config['activation_bits']) in ((4,4),(8,16))
    assert config['kernel_variant'] == 'balanced' and config['keep_ratio'] == 1.0
    assert config['activation_recipe'] == ('dynamic_per_token_per_group128_symmetric_maxabs_narrow_range' if config['activation_bits'] == 4 else 'none')
    model = ROOT/config['model']
    assert digest(model/'config.json') == launch['model_config_sha256']
    assert read(model/'conversion_audit.json')['sha256'] == launch['model_weights_sha256']
    first_service = ROOT/report['batches'][0]['directory']/'service'
    inputs = {}
    for length in (701,2815):
        observed = read(first_service/f'input_{length}.json')
        inputs[str(length)] = {key:observed[key] for key in ('input_ids','pixel_values')}
    return dict(report=path.relative_to(ROOT).as_posix(), report_sha256=digest(path),
        recipe=config, model_weights_sha256=launch['model_weights_sha256'],
        model_config_sha256=launch['model_config_sha256'], legacy_sources_sha256=launch['sources_sha256'],
        frozen_launch_table=report['runtime_contract']['execution']['launch_table'],
        original_smoke_input_tensors=inputs,
        old_system_timing_reused=False,
        new_system_fixed_four_cell_evidence=False,
        evidence_scope='Only repaired recipe, checkpoint and frozen kernel identity are reused. Natural-output smoke and effective execution are checked anew.')


def expected_sources(binding):
    names = set(binding['legacy_sources_sha256'])
    names.update(('navigation_latency_inprocess_20261120.py', Path(__file__).name))
    return {name:digest(ROOT/'checks'/name) for name in sorted(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=GROUPS)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    assert run.is_relative_to(ROOT/'logs/navigation_quant_20261201/stage2') and run.is_dir()
    assert not (run/'launch.json').exists()
    assert 1024 <= args.port < 65536
    binding = legacy_binding(args.group)
    for key in list(os.environ):
        if key.startswith('PROJECT2_'):
            del os.environ[key]
    config = binding['recipe']
    os.environ.update(PROJECT2_STAGE2_METHOD=config['method'], PROJECT2_STAGE2_KEEP_RATIO='1.0',
        PROJECT2_STAGE2_PROFILE='navigation', PROJECT2_STAGE2_RUN_DIR=str(run),
        PROJECT2_W4A16_FIX_VARIANT='stock', PROJECT2_W4A16_FIX_GRAPH='on',
        PROJECT2_REPAIR_WBITS=str(config['weight_bits']), PROJECT2_REPAIR_ABITS=str(config['activation_bits']),
        PROJECT2_PRECISION_WBITS=str(config['weight_bits']), PROJECT2_PRECISION_ABITS=str(config['activation_bits']),
        PROJECT2_LATENCY_EXECUTOR='uni', PROJECT2_LATENCY_PREFILL_INTERVAL='2', PROJECT2_LATENCY_INPROCESS='1')
    os.environ['PYTHONPATH'] = str(ROOT/'checks')+os.pathsep+os.environ.get('PYTHONPATH','')
    versions = {name:version(name) for name in ('lmdeploy','torch','transformers','triton')}
    assert versions == dict(lmdeploy='0.11.1',torch='2.5.1+cu121',transformers='4.57.6',triton='3.1.0')
    # This imports the archived function and archived custom module map unchanged.
    from serve_navigation_precision_repair import recipe
    assert recipe(args.group) == config, 'Archived repaired recipe no longer matches completed fourth-round100'
    import navigation_latency_inprocess_20261120
    assert navigation_latency_inprocess_20261120.install()
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    engine = PytorchEngineConfig(**ENGINE,
        custom_module_map=str(ROOT/'checks/navigation_precision_repair_module_map.py'),
        cache_max_entry_count=.35, enable_metrics=False, enable_mp_engine=True, mp_engine_backend='mp')
    model = ROOT/config['model']
    weight_sha = digest(model/'model.safetensors')
    assert weight_sha == binding['model_weights_sha256'], 'Checkpoint bytes differ from accepted repaired100'
    launch = dict(group=args.group, recipe=config, versions=versions, model_name='navigation-repair-'+args.group,
        model_weights_sha256=weight_sha, model_config_sha256=digest(model/'config.json'),
        engine=json.loads(json.dumps(asdict(engine),default=lambda value:value.value)),
        sources_sha256=expected_sources(binding), historical_repair_binding=binding,
        additional_int8_weight_cache_mib=0,
        scope='Frozen repaired quantization; inprocess/UniExecutor/interval2; full prefill3072; FP16 vision and KV64x64; decode graph; no token compression.')
    (run/'launch.json').write_text(json.dumps(launch,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    from lmdeploy.serve.openai.api_server import serve
    serve(str(model), model_name='navigation-repair-'+args.group, backend='pytorch', backend_config=engine,
        vision_config=VisionConfig(1), server_name='127.0.0.1', server_port=args.port,
        max_concurrent_requests=1, log_level='WARNING', max_log_len=64)


if __name__ == '__main__':
    main()
