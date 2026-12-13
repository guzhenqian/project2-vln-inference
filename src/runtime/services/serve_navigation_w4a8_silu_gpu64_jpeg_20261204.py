"""Independent GM selective visual cache with GPU-hot64 and CPU-cold storage.

The accepted Prefill GEMM selection and checkpoint are unchanged; activation handoff is independently byte-gated. This service is
not authorized to replace any prior accepted100 result or its source files.
"""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from navigation_stage2_common import ROOT,GROUPS,SOURCES,read,write,digest
from navigation_w4a8_silu_evidence_20261204 import DEFAULT_MICRO,micro_binding
from navigation_vision_selective_gpu64_20261204 import contract
import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg

MODES=('groupmajor_dp4a_bn16',)


SOURCE_NAMES=SOURCES+['navigation_w4a16_fix_runtime.py','navigation_repair_runtime.py','navigation_precision_guard.py',
        'navigation_precision_repair_kernels.py','navigation_precision_repair_runtime.py','navigation_latency_inprocess_20261120.py',
        'navigation_w4a8_opt_runtime_20261130.py','navigation_w4a8_opt_kernels_20261130.py',
        'navigation_w4a8_decode_groupmajor_runtime_20261204.py','navigation_w4a8_decode_groupmajor_module_map_20261204.py',
        'navigation_w4a8_decode_gemv_20261204.py','navigation_w4a8_decode_dp4a_20261204.py',
        'navigation_w4a8_decode_groupmajor_20261204.py',Path(__file__).name,
        'navigation_latency_vision_cpu_cache_v2_20261120.py','navigation_latency_vision_qmax_20261120.py',
        'navigation_vision_cache_strict_padding_20261204.py','navigation_vision_cache_strict_20261204.py',
        'serve_navigation_w4a8_decode_groupmajor_20261204.py','navigation_vision_cache_selective_next_20261204.py',
        'navigation_vision_tiered_lru_20261204.py','navigation_vision_tiered_helper_20261204.py',
        'navigation_vision_selective_gpu64_20261204.py','navigation_w4a8_jpeg_preprocess_next_20261204.py','serve_navigation_w4a8_gm_vision_selective_gpu64_20261204.py',
    'serve_navigation_w4a8_gm_gpu64_jpeg_next_20261204.py','navigation_w4a8_silu_fusion_runtime_20261204.py','navigation_w4a8_silu_fusion_module_map_20261204.py',
    'navigation_w4a8_silu_a8_fused_20261204.py','navigation_w4a8_silu_evidence_20261204.py']



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group')
    parser.add_argument('--algorithm',choices=('awq','gptq'),required=True)
    parser.add_argument('--arm',choices=('candidate',),default='candidate')
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--decode-mode',choices=MODES,default='groupmajor_dp4a_bn16')
    parser.add_argument('--silu-mode',choices=('original','fused_silu_a8'),default='fused_silu_a8')
    parser.add_argument('--micro-evidence',default=DEFAULT_MICRO)
    parser.add_argument('--vision-cache',choices=('cpu',),default='cpu')
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    group=args.algorithm+'_w4a8'
    assert args.group is None or args.group==group
    run=args.run_dir.resolve()
    assert run.is_relative_to(ROOT/'logs') and run.is_dir() and not (run/'launch.json').exists()
    for key in list(os.environ):
        if key.startswith('PROJECT2_'):del os.environ[key]
    selection=args.selection.resolve()
    table=read(selection)
    assert table['algorithm']==args.algorithm and table['dispatch_policy']=='representative_17_701_2815'
    assert all(row['config']['representation']=='expanded_nk' for row in table['shapes'])
    os.environ.update(PROJECT2_STAGE2_METHOD=args.algorithm,PROJECT2_STAGE2_KEEP_RATIO='1.0',PROJECT2_STAGE2_PROFILE='navigation',
        PROJECT2_STAGE2_RUN_DIR=str(run),PROJECT2_W4A16_FIX_VARIANT='stock',PROJECT2_W4A16_FIX_GRAPH='on',
        PROJECT2_REPAIR_WBITS='4',PROJECT2_REPAIR_ABITS='8',PROJECT2_PRECISION_WBITS='4',PROJECT2_PRECISION_ABITS='8',
        PROJECT2_LATENCY_EXECUTOR='uni',PROJECT2_LATENCY_PREFILL_INTERVAL='2',PROJECT2_LATENCY_INPROCESS='1',
        PROJECT2_W4A8_OPT_TABLE=str(selection),PROJECT2_W4A8_OPT_ROUTE_AUDIT='summary',PROJECT2_W4A8_DECODE_MODE=args.decode_mode,PROJECT2_W4A8_SILU_MODE=args.silu_mode)
    os.environ['PYTHONPATH']=str(ROOT/'checks')+os.pathsep+os.environ.get('PYTHONPATH','')
    versions={name:version(name) for name in ('lmdeploy','torch','transformers','triton')}
    assert versions==dict(lmdeploy='0.11.1',torch='2.5.1+cu121',transformers='4.57.6',triton='3.1.0')
    from lmdeploy.pytorch.models.patch import update_custom_module_map
    module_map='navigation_w4a8_silu_fusion_module_map_20261204.py'
    update_custom_module_map(str(ROOT/'checks'/module_map))
    import navigation_latency_inprocess_20261120
    assert navigation_latency_inprocess_20261120.install()
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    engine=PytorchEngineConfig(dtype='float16',tp=1,dp=1,session_len=4096,custom_module_map=str(ROOT/'checks'/module_map),
        max_batch_size=1,max_prefill_token_num=3072,cache_max_entry_count=.35,num_gpu_blocks=64,eager_mode=False,
        enable_prefix_caching=False,enable_microbatch=False,enable_metrics=False,quant_policy=0,prefill_interval=2,
        distributed_executor_backend='uni',enable_mp_engine=True,mp_engine_backend='mp')
    names=SOURCE_NAMES
    model=ROOT/GROUPS[args.algorithm]['model']
    weight_sha=digest(model/'model.safetensors')
    assert weight_sha==read(model/'conversion_audit.json')['sha256']==table['model_weights_sha256']
    assert table['kernel_sha256']==digest(ROOT/'checks/navigation_w4a8_opt_kernels_20261130.py')
    micro=micro_binding(args.micro_evidence)
    if micro['algorithm']==args.algorithm:assert micro['model_weights_sha256']==weight_sha
    recipe=dict(method=args.algorithm,model=GROUPS[args.algorithm]['model'],weight_bits=4,activation_bits=8,group_size=128,
        activation_recipe='dynamic_per_token_symmetric_maxabs_narrow_range',checkpoint_unchanged=True,
        prefill_arm='candidate',decode_arm=args.decode_mode,prefill_activation=args.silu_mode)
    model_name='navigation-repair-'+group
    write(run/'launch.json',dict(group=group,arm='candidate',decode_mode=args.decode_mode,prefill_mode=args.silu_mode,silu_fusion_micro_binding=micro,recipe=recipe,model_name=model_name,
        versions=versions,model_weights_sha256=weight_sha,model_config_sha256=digest(model/'config.json'),
        engine=json.loads(json.dumps(asdict(engine),default=lambda value:value.value)),
        sources_sha256={name:digest(ROOT/'checks'/name) for name in dict.fromkeys(names)},
        selection_path=str(selection),selection_sha256=digest(selection),
        vision_cache_contract=contract(args.vision_cache),jpeg_preprocess_contract=jpeg.contract(),
        combined_candidate='Exact SiLU/A8 Prefill fusion plus Strict selective visual output-projection padding, GPU-hot64/CPU-cold total LRU200 plus lossless group-major DP4A bn16 Decode',
        scope='Independent GM combined candidate: frozen expanded W4A8 Prefill GEMM plus exact SiLU/A8 activation fusion, lossless group-major DP4A M1 Decode and separately byte-gated cache with selective output-projection padding. Original strict feature, real tier migration and actual execution receipts required; owned GPU hot budget375MiB and whole-card ceiling12GiB; no navigation acceptance claim.'))
    import navigation_vision_selective_gpu64_20261204
    navigation_vision_selective_gpu64_20261204.install(args.vision_cache)
    jpeg.install(run)
    from lmdeploy.serve.openai.api_server import serve
    serve(str(model),model_name=model_name,backend='pytorch',backend_config=engine,vision_config=VisionConfig(1),
        server_name='127.0.0.1',server_port=args.port,max_concurrent_requests=1,log_level='WARNING',max_log_len=64)


if __name__=='__main__':main()
