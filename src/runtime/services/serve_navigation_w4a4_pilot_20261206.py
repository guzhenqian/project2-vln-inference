"""Serve the frozen W4A4 recipe, with independent language and image optimizations."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil

from serve_navigation_precision_newsystem_20261201 import (
    ROOT, ENGINE, legacy_binding, expected_sources, digest,
)
from serve_navigation_w4a16_latency_20261205 import cache_sources, snapshot
from serve_navigation_w4a16_latency_next_20261205 import VISUAL_FILES

RUN = ROOT/'logs/navigation_w4a4_pilot_20261206'
SELECTION = RUN/'fixed_input_v1/selection.json'
ARMS = ('baseline','vision','prefill','kernel','combined')


def files(binding, arm):
    sources = expected_sources(binding)
    names = [Path(__file__).name]
    extras = {}
    if arm in ('prefill','kernel','combined'):
        names += ['navigation_w4a4_fast_20261206.py','navigation_w4a4_kernel_runtime_20261206.py',
                  'navigation_w4a8_opt_kernels_20261130.py']
        extras[SELECTION.relative_to(ROOT).as_posix()] = digest(SELECTION)
    if arm in ('vision','combined'):
        import navigation_w4a16_fast_pixels_20261205 as fast
        sources.update(cache_sources())
        names += [*VISUAL_FILES,'navigation_w4a16_fast_pixels_20261205.py']
        extras.update(fast.contract()['files'])
    sources.update({name:digest(ROOT/'checks'/name) for name in names})
    return sources,extras


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=('awq_w4a4','gptq_w4a4'),required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--port',type=int,required=True)
    args = p.parse_args()
    run = args.run_dir.resolve()
    assert run.is_relative_to(RUN) and run.is_dir() and not (run/'launch.json').exists()
    binding = legacy_binding(args.group)
    config = binding['recipe']
    for key in list(os.environ):
        if key.startswith('PROJECT2_'):
            del os.environ[key]
    os.environ.update(PROJECT2_STAGE2_METHOD=config['method'],PROJECT2_STAGE2_KEEP_RATIO='1.0',
        PROJECT2_STAGE2_PROFILE='navigation',PROJECT2_STAGE2_RUN_DIR=str(run),
        PROJECT2_W4A16_FIX_VARIANT='stock',PROJECT2_W4A16_FIX_GRAPH='on',
        PROJECT2_REPAIR_WBITS='4',PROJECT2_REPAIR_ABITS='4',PROJECT2_PRECISION_WBITS='4',PROJECT2_PRECISION_ABITS='4',
        PROJECT2_LATENCY_EXECUTOR='uni',PROJECT2_LATENCY_PREFILL_INTERVAL='2',PROJECT2_LATENCY_INPROCESS='1')
    os.environ['PYTHONPATH'] = str(ROOT/'checks')+os.pathsep+os.environ.get('PYTHONPATH','')
    from serve_navigation_precision_repair import recipe
    import navigation_latency_inprocess_20261120 as inprocess
    assert recipe(args.group)==config and inprocess.install()
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    engine=PytorchEngineConfig(**ENGINE, custom_module_map=str(ROOT/'checks/navigation_precision_repair_module_map.py'),
        cache_max_entry_count=.35,enable_metrics=False,enable_mp_engine=True,mp_engine_backend='mp')
    model=ROOT/config['model']
    assert digest(model/'model.safetensors')==binding['model_weights_sha256']
    versions={name:version(name) for name in ('lmdeploy','torch','transformers','triton')}
    assert versions==dict(lmdeploy='0.11.1',torch='2.5.1+cu121',transformers='4.57.6',triton='3.1.0')
    sources,extras=files(binding,args.arm)
    snapshot(run,sources)
    for name,expected in extras.items():
        target=run/'source_snapshot'/name
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/name,target)
        assert digest(target)==expected
    launch=dict(group=args.group,variant=args.arm,recipe=config,versions=versions,
        model_name='navigation-repair-'+args.group,model_weights_sha256=binding['model_weights_sha256'],
        model_config_sha256=binding['model_config_sha256'],engine=json.loads(json.dumps(asdict(engine),default=lambda v:v.value)),
        sources_sha256=sources,extra_sources_sha256=extras,historical_repair_binding=binding)
    if args.arm in ('prefill','kernel','combined'):
        import navigation_w4a4_kernel_runtime_20261206 as kernels
        kernels.install(run,args.group,args.arm,SELECTION)
    if args.arm in ('vision','combined'):
        import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
        import navigation_w4a16_visual_miss_20261205 as visual
        import navigation_w4a16_fast_pixels_20261205 as fast
        jpeg.CAPACITY=200
        jpeg.CPU_PIXEL_BYTES=1450*2**20
        launch.update(vision_cache_contract=visual.contract('cpu'),jpeg_preprocess_contract=jpeg.contract(),
                      visual_miss_contract=visual.miss_contract(),fast_pixel_contract=fast.contract())
    (run/'launch.json').write_text(json.dumps(launch,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.arm in ('vision','combined'):
        assert visual.install('cpu')
        jpeg.install(run)
        fast.install(run)
    from lmdeploy.serve.openai.api_server import serve
    serve(str(model),model_name=launch['model_name'],backend='pytorch',backend_config=engine,
          vision_config=VisionConfig(1),server_name='127.0.0.1',server_port=args.port,
          max_concurrent_requests=1,log_level='WARNING',max_log_len=64)


if __name__=='__main__':
    main()
