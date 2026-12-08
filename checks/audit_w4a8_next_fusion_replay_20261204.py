"""Verify optional SiLU/A8 fusion without relaxing the unchanged GM backbone checks."""
from pathlib import Path

from navigation_stage2_common import read, digest, ROOT
from navigation_w4a8_silu_evidence_20261204 import audit_install, audit_numeric, audit_request


def audit_fusion_launch(service, binding):
    launch=read(service/'launch.json')
    effective=read(service/'effective_inprocess_engine.json')
    assert launch['sources_sha256']==binding['service_source_sha256']
    assert launch['model_weights_sha256']==binding['model_weights_sha256'] and launch['selection_sha256']==binding['selection_sha256']
    assert launch['decode_mode']=='groupmajor_dp4a_bn16'
    assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
    assert effective['model_class'].endswith('W4A8DecodeCandidateModel')
    required=dict(dtype='float16',tp=1,dp=1,session_len=4096,max_batch_size=1,max_prefill_token_num=3072,
        num_gpu_blocks=64,block_size=64,prefill_interval=2,eager_mode=False,enable_prefix_caching=False,
        enable_microbatch=False,quant_policy=0,distributed_executor_backend='uni')
    for key,value in required.items():
        assert launch['engine'][key]==value==effective['effective_engine_config'][key]
    assert not effective['effective_engine_config']['enable_mp_engine']
    assert read(service/'execution_audit.json')['first_native_forward_verified'] and read(service/'startup_graph_capture.json')['actual_capture_observed']
    gm=read(service/'w4a8_decode_install.json')
    assert gm['mode']==launch['decode_mode'] and gm['projection_count']==144 and not gm['weight_requantization']
    assert not gm['prefill_unchanged'] and gm['prefill_gemm_unchanged'] and gm['gm_decode_unchanged']
    repack=read(service/'w4a8_decode_repack.json')
    assert repack['decode_layout']=='group_major' and repack['projection_count']==144
    assert repack['all_actual_weight_buffers_byte_verified'] and repack['all_groupmajor_word_roundtrips_byte_verified']
    assert repack['original_weight_tensor_allocation_reused'] and repack['disk_checkpoint_unchanged']
    audit_install(service,'fused_silu_a8')
    return launch,effective


def verify_fusion_requests(service,rows):
    audit_numeric(service,'fused_silu_a8')
    evidence=[]
    for row in rows:
        r=audit_request(service,row['timing_index'],'fused_silu_a8')
        evidence.append(dict(file=r['source'],sha256=r['sha256']))
    return evidence


def compare_engine(a,b):
    # The custom module registers the fused implementation. All execution settings
    # and the mathematical quantization recipe retain the reference values.
    for key in ('engine','effective_engine_config'):
        x,y=(s['engine'] if key=='engine' else s['effective_execution']['effective_engine_config'] for s in (a,b))
        assert {k:v for k,v in x.items() if k!='custom_module_map'}=={k:v for k,v in y.items() if k!='custom_module_map'}
        assert 'silu' in str(y['custom_module_map']).lower()
    for key,value in a['recipe'].items():
        assert b['recipe'][key]==value, key
