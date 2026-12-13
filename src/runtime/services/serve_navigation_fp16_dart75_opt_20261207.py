"""Matched FP16 + 75% DART variants for the fixed four-case navigation screen."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path

from navigation_stage2_common import ROOT, read, write, digest
from serve_navigation_precision_newsystem_20261201 import ENGINE
from serve_navigation_w4a16_latency_20261205 import cache_sources, snapshot

RUN = ROOT / 'logs/navigation_fp16_dart75_opt_20261207'
REFERENCE = ROOT / 'logs/navigation_combo150_20261126/v2/validation/fp16/on/service/launch.json'
MODEL_ID = 'navigation-combo-fp16-dart'
ARMS = ('baseline', 'vision', 'selector', 'combined', 'combined_p2')
VISUAL = ('vision', 'combined', 'combined_p2')
ACCELERATED = ('selector', 'combined', 'combined_p2')
MAP = ROOT / 'checks/navigation_combo_module_map_20261126.py'


def files(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    shared = read(REFERENCE)['sources_sha256']
    assert all(digest(ROOT/'checks'/n) == h for n,h in shared.items())
    names = [Path(__file__).name, 'navigation_dart_runtime.py']
    if arm in VISUAL:
        shared.update(cache_sources())
        names.append('navigation_w4a16_fast_pixels_20261205.py')
    if arm in ACCELERATED:
        names.append('navigation_fp16_dart75_selector_20261207.py')
    return shared | {name:digest(ROOT/'checks'/name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    assert run.is_relative_to(RUN) and run.is_dir() and not (run/'launch.json').exists()
    assert 1024 <= args.port < 65536
    for key in list(os.environ):
        if key.startswith('PROJECT2_'):
            del os.environ[key]
    # The frozen combo adapter initializes the native base class at keep=1,
    # then installs the layer-2 75% route and graph-safe compact upper-layer KV.
    os.environ.update(PROJECT2_STAGE2_METHOD='fp16', PROJECT2_STAGE2_KEEP_RATIO='1.0',
        PROJECT2_STAGE2_PROFILE='navigation', PROJECT2_STAGE2_RUN_DIR=str(run),
        PROJECT2_W4A16_FIX_VARIANT='stock', PROJECT2_W4A16_FIX_GRAPH='on',
        PROJECT2_REPAIR_WBITS='16', PROJECT2_REPAIR_ABITS='16',
        PROJECT2_COMBO_TOKEN='dart', PROJECT2_COMBO_REFERENCE='0',
        PROJECT2_LATENCY_EXECUTOR='uni', PROJECT2_LATENCY_PREFILL_INTERVAL='2',
        PROJECT2_LATENCY_INPROCESS='1')
    os.environ['PYTHONPATH'] = str(ROOT/'checks') + os.pathsep + os.environ.get('PYTHONPATH','')
    reference = read(REFERENCE)
    assert reference['group']=='fp16' and reference['token']=='none'
    assert reference['recipe']['weight_bits']==reference['recipe']['activation_bits']==16
    sources = files(args.arm)
    snapshot(run,sources)
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    from lmdeploy.pytorch.models.patch import update_custom_module_map
    from navigation_latency_inprocess_20261120 import install
    assert install()
    update_custom_module_map(str(MAP))
    engine = PytorchEngineConfig(**ENGINE, custom_module_map=str(MAP), cache_max_entry_count=.35,
        enable_metrics=False, enable_mp_engine=True, mp_engine_backend='mp')
    engine_dict = json.loads(json.dumps(asdict(engine),default=lambda x:x.value))
    assert engine_dict == reference['engine'], 'Common system settings changed'
    versions = {n:version(n) for n in reference['versions']}
    assert versions == reference['versions']
    model = ROOT/reference['recipe']['model']
    weights_sha = digest(model/'model.safetensors')
    config_sha = digest(model/'config.json')
    assert weights_sha==reference['model_weights_sha256'] and config_sha==reference['model_config_sha256']
    pivots = 2 if args.arm=='combined_p2' else 4
    info = dict(group='fp16', variant=args.arm, token='dart', graph='on',
        model_name=MODEL_ID, model_weights_sha256=weights_sha, model_config_sha256=config_sha,
        recipe=reference['recipe'], engine=engine_dict, versions=versions, keep_ratio=.75,
        selector=dict(device='cuda' if args.arm in ACCELERATED else 'cpu',
            visual_pivots=pivots, text_pivots=pivots, prune_before_layer_index=2,
            budget='ceil(0.75 * visual token count) separately for each image',
            reserved_kv_blocks=64, block_size=64),
        sources_sha256=sources, native_fp16_reference=REFERENCE.relative_to(ROOT).as_posix(),
        native_fp16_reference_sha256=digest(REFERENCE))
    if args.arm in VISUAL:
        import navigation_vision_cache_selective_next_20261204 as vision
        import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
        import navigation_w4a16_fast_pixels_20261205 as pixels
        # Clarify that this cache sits BEFORE the DART pruning stage. The
        # historical source's no-compression claim only describes its own path.
        info.update(vision_cache_contract=vision.contract('cpu'),
            vision_cache_scope='All four original visual feature arrays are assembled in order before independent language-layer DART pruning.',
            jpeg_preprocess_contract=jpeg.contract(), fast_pixel_contract=pixels.contract())
    write(run/'launch.json',info)
    if args.arm in VISUAL:
        assert vision.install('cpu')
        jpeg.install(run)
        pixels.install(run)
    if args.arm in ACCELERATED:
        from navigation_fp16_dart75_selector_20261207 import install_selector
        install_selector(args.arm,run)
    from lmdeploy.serve.openai.api_server import serve
    serve(str(model), model_name=MODEL_ID, backend='pytorch', backend_config=engine,
        vision_config=VisionConfig(1), server_name='127.0.0.1', server_port=args.port,
        max_concurrent_requests=1, log_level='WARNING', max_log_len=64)


if __name__ == '__main__':
    main()
