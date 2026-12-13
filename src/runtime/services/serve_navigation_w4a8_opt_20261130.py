"""Fresh matched W4A8 optimization services; historical artifacts stay read-only.

All arms use the guarded native in-process engine, complete prefill, and the
same decode scheduling interval. The candidate only replaces prefill linears.
"""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path

from navigation_stage2_common import ROOT, GROUPS, SOURCES, read, write, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', help='Compatibility identity used by the historical fixed-input client')
    parser.add_argument('--algorithm', choices=('awq', 'gptq'), required=True)
    parser.add_argument('--arm', choices=('w4a16', 'old_w4a8', 'candidate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--route-audit', choices=('summary', 'full'), default='summary')
    args = parser.parse_args()
    if (args.arm == 'candidate') != (args.selection is not None):
        parser.error('--selection is required only for the candidate arm')
    run = args.run_dir.resolve()
    if not run.is_relative_to(ROOT / 'logs') or not run.is_dir():
        raise ValueError('run-dir must be a fresh existing directory under project logs')
    if (run / 'launch.json').exists():
        raise FileExistsError(run / 'launch.json')
    versions = {name: version(name) for name in ('lmdeploy', 'torch', 'transformers', 'triton')}
    expected_versions = dict(lmdeploy='0.11.1', torch='2.5.1+cu121',
                             transformers='4.57.6', triton='3.1.0')
    if versions != expected_versions:
        raise RuntimeError(f'Unexpected software versions: {versions}')
    ab = 16 if args.arm == 'w4a16' else 8
    group_name = f'{args.algorithm}_w4a{ab}'
    if args.group is not None and args.group != group_name:
        raise ValueError(f'Group {args.group} does not match {args.algorithm}/{args.arm}')
    # Remove unrelated opt-in experiment switches from inherited environments.
    for key in list(os.environ):
        if key.startswith('PROJECT2_LATENCY_') or key.startswith('PROJECT2_W4A8_OPT_'):
            os.environ.pop(key)
    os.environ.update(
        PROJECT2_STAGE2_METHOD=args.algorithm, PROJECT2_STAGE2_KEEP_RATIO='1.0',
        PROJECT2_STAGE2_PROFILE='navigation', PROJECT2_STAGE2_RUN_DIR=str(run),
        PROJECT2_W4A16_FIX_VARIANT='stock', PROJECT2_W4A16_FIX_GRAPH='on',
        PROJECT2_REPAIR_WBITS='4', PROJECT2_REPAIR_ABITS=str(ab),
        PROJECT2_PRECISION_WBITS='4', PROJECT2_PRECISION_ABITS=str(ab),
        PROJECT2_LATENCY_INPROCESS='1', PROJECT2_LATENCY_EXECUTOR='uni',
        PROJECT2_LATENCY_PREFILL_INTERVAL='2', PROJECT2_W4A8_OPT_ARM=args.arm,
        PROJECT2_W4A8_OPT_ROUTE_AUDIT=args.route_audit)
    os.environ['PYTHONPATH'] = str(ROOT / 'checks') + os.pathsep + os.environ.get('PYTHONPATH', '')
    if args.arm == 'candidate':
        selection = args.selection.resolve()
        if not selection.is_file():
            raise FileNotFoundError(selection)
        os.environ['PROJECT2_W4A8_OPT_TABLE'] = str(selection)
        module_map = 'navigation_w4a8_opt_module_map_20261130.py'
    elif args.arm == 'old_w4a8':
        module_map = 'navigation_precision_repair_module_map.py'
    else:
        module_map = 'navigation_repair_module_map.py'

    from lmdeploy.pytorch.models.patch import update_custom_module_map
    update_custom_module_map(str(ROOT / 'checks' / module_map))
    import navigation_latency_inprocess_20261120
    navigation_latency_inprocess_20261120.install()
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    engine = PytorchEngineConfig(
        dtype='float16', tp=1, dp=1, session_len=4096,
        custom_module_map=str(ROOT / 'checks' / module_map),
        max_batch_size=1, max_prefill_token_num=3072, cache_max_entry_count=.35,
        num_gpu_blocks=64, eager_mode=False, enable_prefix_caching=False,
        enable_microbatch=False, enable_metrics=False, quant_policy=0,
        prefill_interval=2, distributed_executor_backend='uni',
        enable_mp_engine=True, mp_engine_backend='mp')
    names = SOURCES + [
        'navigation_w4a16_fix_runtime.py', 'navigation_repair_runtime.py',
        'navigation_latency_inprocess_20261120.py',
        'serve_navigation_w4a8_opt_20261130.py', module_map]
    if ab == 16:
        names += ['navigation_w4a16_candidate_kernels.py', 'navigation_w4a16_repair_kernels.py']
    else:
        names += ['navigation_precision_guard.py', 'navigation_precision_repair_kernels.py',
                  'navigation_precision_repair_runtime.py']
    if args.arm == 'candidate':
        names += ['navigation_w4a8_opt_runtime_20261130.py', 'navigation_w4a8_opt_kernels_20261130.py']
    model = ROOT / GROUPS[args.algorithm]['model']
    weight_sha = digest(model / 'model.safetensors')
    if weight_sha != read(model / 'conversion_audit.json')['sha256']:
        raise RuntimeError('Original frozen checkpoint hash mismatch')
    recipe = dict(method=args.algorithm, model=GROUPS[args.algorithm]['model'],
                  weight_bits=4, activation_bits=ab, group_size=128,
                  activation_recipe='none' if ab == 16 else
                                    'dynamic_per_token_symmetric_maxabs_narrow_range',
                  checkpoint_unchanged=True, prefill_arm=args.arm,
                  decode_arm='w4a16' if ab == 16 else 'old_w4a8')
    model_name = 'navigation-repair-' + group_name
    write(run / 'launch.json', dict(
        group=group_name, arm=args.arm, recipe=recipe,
        model_name=model_name, versions=versions, model_weights_sha256=weight_sha,
        model_config_sha256=digest(model / 'config.json'),
        engine=json.loads(json.dumps(asdict(engine), default=lambda value: value.value)),
        sources_sha256={name: digest(ROOT / 'checks' / name) for name in dict.fromkeys(names)},
        selection_path=str(args.selection.resolve()) if args.selection else None,
        selection_sha256=digest(args.selection.resolve()) if args.selection else None,
        route_audit=args.route_audit,
        scope='New matched cohort: inprocess/uni, interval2, full prefill3072, '
              'FP16 KV64x64, batch1, decode graph, no token pruning. '
              'Do not divide HTTP times by the historical multiprocess interval16 cohort.'))
    from lmdeploy.serve.openai.api_server import serve
    serve(str(model), model_name=model_name, backend='pytorch', backend_config=engine,
          vision_config=VisionConfig(1), server_name='127.0.0.1', server_port=args.port,
          max_concurrent_requests=1, log_level='WARNING', max_log_len=64)


if __name__ == '__main__':
    main()
