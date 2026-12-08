"""Check all 36 selected gates and every real navigation request's unchanged native Decode replay."""
from navigation_stage2_common import ROOT,digest,read


def audit_fused36(directory,result):
    service=directory/'service'
    path=service/'w4a16_fused36_install.json'
    setup=read(path)
    spec=ROOT/setup['selection']
    choice=read(spec)
    launch=read(service/'launch.json')
    assert setup['selection_sha256']==digest(spec)==launch['extra_sources_sha256'][setup['selection']]
    assert not any('marlin' in f.lower() for f in (*launch['extra_sources_sha256'],*launch['sources_sha256']))
    assert choice['decode']=='frozen native' and setup['decode']=='frozen_native' and setup['decode_weight_cache_bytes']==0
    assert setup['weights_sha256']==result['model_weights_sha256'] and setup['original_w4_retained']
    assert setup['active_gate_backend']==dict(backend='fused',config=[64,128,4,2],interleaved=True)
    assert choice['groups'][setup['method']]['selection']=='fused_interleaved'
    assert [r['layer'] for r in setup['gate_layers']]==choice['layers']==list(range(36)) and not setup['compact_layers']
    assert all(r['weight_bytes']==95*2**20 and r['rows_bitwise_equal_after_silu']==[2810,2815] for r in setup['gate_layers'])
    assert setup['combined_bytes']==3420*2**20 and setup['gate_cache_mib']==3420
    assert result['sampled_whole_card_peak_mib']<=choice['memory_budget']['card_mib']
    receipts=[]
    replays=gates=0
    for i in range(result['timing_navigation_first_actual_request'],result['timing_end_exclusive']):
        trace=read(service/f'timing_{i:03d}.json')
        receipt=service/f'w4a16_fused36_request_{i:04d}.json'
        row=read(receipt)
        assert row['index']==trace['index']==i
        pre=[s['rows'] for s in trace['steps'] if s['phase']=='prefill']
        dec=[s for s in trace['steps'] if s['phase']=='decode']
        assert all(s['rows']==1 and s['execution_mode']=='replay' for s in dec)
        expected=sum(1759<=m<=3072 for m in pre)*36
        assert row['all_prefill_projections']==len(pre)*144 and row['selected_dense_gate_projections']==expected
        assert row['native_prefill_projections']==len(pre)*144-expected
        assert row['captured_native_decode_projections']==144 and row['actual_decode_replays']==len(dec)
        replays+=len(dec)
        gates+=expected
        receipts.append(dict(index=i,prefill_rows=pre,actual_fused_gates=expected,actual_decode_replays=len(dec),
                             source=receipt.relative_to(ROOT).as_posix(),sha256=digest(receipt)))
    assert len(receipts)==result['actual_model_calls'] and replays>0 and gates>0
    return dict(install_sha256=digest(path),extra_resident_mib=3420,actual_fused_gates=gates,
                actual_native_decode_replays=replays,formal_request_receipts=receipts)
