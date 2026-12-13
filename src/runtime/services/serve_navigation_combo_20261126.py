"""Owned service for the frozen four-combination/150-case experiment."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path

from navigation_stage2_common import ROOT, SOURCES, read, write, digest
from serve_navigation_repair import recipe
from lmdeploy.pytorch.models.patch import update_custom_module_map

MODULE_MAP = 'navigation_combo_module_map_20261126.py'
update_custom_module_map(str(ROOT/'checks'/MODULE_MAP))
if os.environ.get('PROJECT2_LATENCY_INPROCESS') == '1':
    from navigation_latency_inprocess_20261120 import install
    install()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=('fp16','awq_w4a16','gptq_w4a16'), required=True)
    parser.add_argument('--token', choices=('none','dart','sparsevlm'), required=True)
    parser.add_argument('--graph', choices=('on','off'), default='on')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    config = recipe(args.group)
    run = args.run_dir.resolve()
    assert run.is_relative_to(ROOT/'logs') and run.is_dir()
    versions = {n:version(n) for n in ('lmdeploy','torch','transformers','triton')}
    assert versions == dict(lmdeploy='0.11.1', torch='2.5.1+cu121', transformers='4.57.6', triton='3.1.0')
    os.environ.update(PROJECT2_STAGE2_METHOD=config['method'], PROJECT2_STAGE2_KEEP_RATIO='1.0',
        PROJECT2_STAGE2_PROFILE='navigation', PROJECT2_STAGE2_RUN_DIR=str(run),
        PROJECT2_W4A16_FIX_VARIANT='stock', PROJECT2_W4A16_FIX_GRAPH=args.graph,
        PROJECT2_REPAIR_WBITS=str(config['weight_bits']), PROJECT2_REPAIR_ABITS='16',
        PROJECT2_COMBO_TOKEN=args.token, PROJECT2_COMBO_REFERENCE='1' if args.graph=='off' else '0')
    os.environ['PYTHONPATH'] = str(ROOT/'checks')+os.pathsep+os.environ.get('PYTHONPATH','')
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    engine = PytorchEngineConfig(dtype='float16',tp=1,dp=1,session_len=4096,
        custom_module_map=str(ROOT/'checks'/MODULE_MAP), max_batch_size=1,
        max_prefill_token_num=3072, cache_max_entry_count=.35, num_gpu_blocks=64,
        eager_mode=args.graph=='off', enable_prefix_caching=False, enable_microbatch=False,
        enable_metrics=False, quant_policy=0, prefill_interval=2,
        distributed_executor_backend='uni', enable_mp_engine=True, mp_engine_backend='mp')
    names = sorted(set(SOURCES+['navigation_w4a16_fix_runtime.py','navigation_repair_runtime.py',
        'navigation_repair_module_map.py','serve_navigation_repair.py','navigation_w4a16_candidate_kernels.py',
        'navigation_w4a16_repair_kernels.py','navigation_awq_dart_runtime.py','navigation_dart_selection.py',
        'navigation_latency_inprocess_20261120.py','navigation_combo_runtime_20261126.py',MODULE_MAP,
        'serve_navigation_combo_20261126.py']))
    model = ROOT/config['model']
    sha = digest(model/'model.safetensors')
    expected = 'b72a10c2b89a78f43c3c8bb05c4495b7d76dee85ec79f7125d9d795302aaa54b' if args.group=='fp16' else read(model/'conversion_audit.json')['sha256']
    assert sha == expected
    write(run/'launch.json', dict(group=args.group, token=args.token, graph=args.graph, recipe=config,
        model_name='navigation-combo-'+args.group+'-'+args.token, versions=versions,
        model_weights_sha256=sha, model_config_sha256=digest(model/'config.json'),
        engine=json.loads(json.dumps(asdict(engine),default=lambda x:x.value)),
        sources_sha256={n:digest(ROOT/'checks'/n) for n in names},
        keep_ratio=1. if args.token=='none' else .75, scope='Latest in-process/interval2, frozen W4 kernels, compact KV decode graph'))
    from lmdeploy.serve.openai.api_server import serve
    serve(str(model), model_name='navigation-combo-'+args.group+'-'+args.token, backend='pytorch',
        backend_config=engine,vision_config=VisionConfig(1),server_name='127.0.0.1',server_port=args.port,
        max_concurrent_requests=1,log_level='WARNING',max_log_len=64)


if __name__ == '__main__':
    main()
