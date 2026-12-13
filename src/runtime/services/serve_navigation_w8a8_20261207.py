import argparse
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from serve_navigation_precision_newsystem_20261201 import ROOT,ENGINE,legacy_binding,expected_sources,digest
from serve_navigation_w4a16_latency_20261205 import cache_sources,snapshot
from serve_navigation_w4a16_latency_next_20261205 import VISUAL_FILES

RUN=ROOT/'logs/navigation_w8a8_20261207'
ARMS=('baseline','vision','kernel','combined','wide')
VISUAL=('vision','combined','wide')
MAP=ROOT/'checks/navigation_w8a8_model_map_20261207.py'


def binding_for(model):
    b=legacy_binding(model+'_w8a16')
    b['recipe']=dict(b['recipe'],activation_bits=8,activation_storage='signed_int8',activation_storage_bits=8,
        activation_recipe='dynamic_per_token_symmetric_maxabs_narrow_range',compute='int8_mma_with_group_zero_correction',
        kernel_variant='W8A8',previous_activation_recipe='none')
    return b


def files(b,arm):
    names=[Path(__file__).name,MAP.name,'navigation_w8a8_runtime_20261207.py','navigation_w8a8_kernels_20261207.py',
           'navigation_w4a8_decode_dp4a_20261204.py']
    sources=expected_sources(b)
    if arm in VISUAL:
        sources.update(cache_sources())
        names.extend([*VISUAL_FILES,'navigation_w4a16_fast_pixels_20261205.py'])
    return sources|{n:digest(ROOT/'checks'/n) for n in names}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=('awq_w8a8','gptq_w8a8'),required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    args=p.parse_args()
    run=args.run_dir.resolve()
    assert run.is_relative_to(RUN) and run.is_dir() and not (run/'launch.json').exists()
    alg=args.group.split('_')[0]
    b=binding_for(alg)
    cfg=b['recipe']
    os.environ.update(PROJECT2_STAGE2_METHOD=alg,PROJECT2_STAGE2_KEEP_RATIO='1.0',PROJECT2_STAGE2_PROFILE='navigation',
        PROJECT2_STAGE2_RUN_DIR=str(run),PROJECT2_W4A16_FIX_VARIANT='stock',PROJECT2_W4A16_FIX_GRAPH='on',
        PROJECT2_PRECISION_WBITS='8',PROJECT2_PRECISION_ABITS='8',PROJECT2_W8A8_ARM=args.arm,
        PROJECT2_LATENCY_EXECUTOR='uni',PROJECT2_LATENCY_PREFILL_INTERVAL='2',PROJECT2_LATENCY_INPROCESS='1')
    os.environ['PYTHONPATH']=str(ROOT/'checks')+os.pathsep+os.environ.get('PYTHONPATH','')
    import navigation_latency_inprocess_20261120 as inprocess
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    assert inprocess.install()
    engine=PytorchEngineConfig(**ENGINE,custom_module_map=str(MAP),cache_max_entry_count=.35,enable_metrics=False,
        enable_mp_engine=True,mp_engine_backend='mp')
    local=ROOT/cfg['model']
    assert digest(local/'model.safetensors')==b['model_weights_sha256']
    src=files(b,args.arm)
    snapshot(run,src)
    info=dict(group=args.group,variant=args.arm,recipe=cfg,model_name='navigation-repair-'+args.group,
              model_weights_sha256=b['model_weights_sha256'],model_config_sha256=b['model_config_sha256'],
              versions={n:version(n) for n in ('lmdeploy','torch','triton','transformers')},sources_sha256=src,
              engine=json.loads(json.dumps(asdict(engine),default=lambda x:x.value)))
    if args.arm in VISUAL:
        import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
        import navigation_w4a16_visual_miss_20261205 as vision
        import navigation_w4a16_fast_pixels_20261205 as pixels
        jpeg.CAPACITY=200
        jpeg.CPU_PIXEL_BYTES=1450*2**20
        info.update(vision_cache_contract=vision.contract('cpu'),jpeg_preprocess_contract=jpeg.contract(),
                    visual_miss_contract=vision.miss_contract(),fast_pixel_contract=pixels.contract())
    (run/'launch.json').write_text(json.dumps(info,indent=2))
    if args.arm in VISUAL:
        assert vision.install('cpu')
        jpeg.install(run)
        pixels.install(run)
    from lmdeploy.pytorch.models.patch import update_custom_module_map
    update_custom_module_map(str(MAP))
    from lmdeploy.serve.openai.api_server import serve
    serve(str(local),model_name=info['model_name'],backend='pytorch',backend_config=engine,vision_config=VisionConfig(1),
          server_name='127.0.0.1',server_port=args.port,max_concurrent_requests=1,log_level='WARNING',max_log_len=64)


if __name__=='__main__':
    main()
