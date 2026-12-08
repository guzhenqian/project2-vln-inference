"""CPU-only source and receipt contracts for the isolated SiLU/A8 experiment."""
from pathlib import Path
from navigation_stage2_common import ROOT,read,digest

DEFAULT_MICRO='logs/navigation_w4a8_next_20261204/awq_silu_a8_2815_v1/result.json'
MODES=('original','fused_silu_a8')


def micro_binding(path):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    path=path.resolve();assert path.is_relative_to(ROOT/'logs')
    result=read(path)
    assert result['status']=='complete' and result['strict_gate_passed']
    assert len(result['numerical'])==4 and all(all(r[k] for k in ('half_bitwise_finite','a8_bitwise','scale_bitwise_finite','full_mlp_bitwise_finite')) for r in result['numerical'])
    assert len(result['dynamic_graph_numeric'])==6
    assert all(r['unit_bitwise_finite'] and r['repeated_bitwise_finite'] for r in result['dynamic_graph_numeric'])
    for name,sha in result['source_sha256'].items():assert digest(ROOT/'checks'/name)==sha
    native={result['native_'+kind+'_source']:result['native_'+kind+'_sha256'] for kind in ('activation','backend','mlp')}
    for name,sha in native.items():assert digest(Path(name))==sha
    return dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),algorithm=result['algorithm'],
        model_weights_sha256=result['model_weights_sha256'],source_sha256=result['source_sha256'],
        native_sources_sha256=native,native_mlp_source=result['native_mlp_source'],strict_gate_passed=True,
        scope='Frozen operator implementation gate; same-algorithm weight binding when available; every deployed weight and all36 actual MLP inputs separately gated in excluded smokes')


def audit_install(service,mode):
    assert mode in MODES
    r=read(service/'w4a8_silu_install.json')
    assert r['mode']==mode and r['layer_count']==36 and len(set(r['layers']))==36
    assert r['prefill_only'] and r['decode_mode']=='groupmajor_dp4a_bn16' and r['decode_native_silu_unchanged']
    assert r['original_prefill_integer_matmul_and_cache_unchanged'] and r['new_persistent_weight_bytes']==0
    assert r['fp16_intermediate_rounding_preserved'] and r['install_before_native_decode_capture']
    launch=read(service/'launch.json')
    assert launch['prefill_mode']==mode and launch['silu_fusion_micro_binding']==r['micro_binding']
    assert r['micro_binding']==micro_binding(r['micro_binding']['source'])
    return r


def audit_numeric(service,mode):
    if mode=='original':return []
    evidence=[]
    for i in (0,1):
        path=service/f'w4a8_silu_numeric_{i:04d}.json';r=read(path)
        assert r['index']==i and r['excluded'] and r['passed'] and r['layer_count']==36
        assert len(r['layers'])==36 and len({x['module'] for x in r['layers']})==36
        assert all(all(x[k] for k in ('half_bitwise_finite','a8_bitwise','scale_bitwise_finite')) for x in r['layers'])
        evidence.append(dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path)))
    return evidence


def audit_request(service,index,mode):
    path=service/f'w4a8_silu_execution_{index:03d}.json';r=read(path)
    assert r['index']==index and r['mode']==mode and r['prefill_steps']==1
    expected=36 if mode=='fused_silu_a8' else 0
    assert r['fused_activation_layer_count']==r['prequantized_down_layer_count']==expected
    assert len(r['activation_calls'])==len(r['down_calls'])==expected
    assert r['activation_calls']==r['down_calls'] and all(v==1 for v in r['activation_calls'].values())
    assert r['no_pending_handoff'] and r['decode_fusion_calls']==0 and r['gm_decode_unchanged']
    assert r['prefill_integer_matmul_unchanged'] and r['compile_cache_unchanged']
    if index>=2:assert r['formal_extra_numeric_checks'] is False
    return dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),receipt=r)


def fixed_binding(path,algorithm):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    if path.is_dir():path=path/'result.json'
    result=read(path)
    assert result['status']=='complete' and result['fullmodel_output_gate']=='passed'
    compared=result['comparisons']
    assert compared and all(c['exact_output_tokens_equal'] and c['all_repeated_outputs_equal'] and c['input_payload_equal'] for c in compared)
    # A preregistered AB/BA short fixed study is an output gate for its cell,
    # explicitly not the older complete four-cell gate.
    assert {tuple(c['order']) for c in compared}=={('original','fused_silu_a8'),('fused_silu_a8','original')} or result['complete_four_cell_gate']
    tested=[s for s in result['sessions'] if s['session']['prefill_mode']=='fused_silu_a8']
    assert tested and all(s['session']['algorithm']==algorithm for s in tested)
    for s in tested:
        assert all(c['n']>=10 for c in s['cells'].values())
        for name,sha in s['service_sources_sha256'].items():assert digest(ROOT/'checks'/name)==sha
        service=path.parent/s['directory']/'service'
        audit_install(service,'fused_silu_a8');audit_numeric(service,'fused_silu_a8')
        for row in s['measurements']:audit_request(service,row['index'],'fused_silu_a8')
    t=tested[0]
    return dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path),algorithm=algorithm,
        model_weights_sha256=t['model_weights_sha256'],source_sha256=t['service_sources_sha256'],
        requested_engine=t['engine'],effective_engine=t['effective_execution']['effective_engine_config'],
        actual_input_tensors=result['actual_input_tensors'],completed_cells=result['completed_cells'],
        complete_four_cell_gate=result['complete_four_cell_gate'],
        scope='Independent measured SiLU fixed output and execution gate; navigation and combined cache effects remain separately evaluated')
