"""Check the immutable 12-layer route, all 144 quantized projections and each real navigation call."""
import math
from collections import Counter

from navigation_stage2_common import ROOT, digest, read


def audit_combo12(directory, result):
    service = directory/'service'
    installation = service/'w4a16_combo12_install.json'
    setup = read(installation)
    launch = read(service/'launch.json')
    plan_file = ROOT/setup['selection']
    plan = read(plan_file)
    assert digest(plan_file) == setup['selection_sha256'] == launch['extra_sources_sha256'][setup['selection']]
    parent = ROOT/plan['reference_selection']
    assert digest(parent) == plan['reference_selection_sha256']
    prior = read(parent)
    assert plan['groups'] == prior['groups'] and plan['memory_budget'] == prior['memory_budget']
    assert plan['qualified_rows'] == prior['qualified_rows'] == [1759,3072]
    assert setup['weights_sha256'] == result['model_weights_sha256'] and setup['original_w4_retained']
    assert setup['active_gate_backend'] == dict(backend='fused', config=[64,128,4,2], interleaved=True)
    assert [r['layer'] for r in setup['gate_layers']] == plan['layers'] == list(range(12))
    assert [r['layer'] for r in setup['compact_layers']] == plan['native_compact_layers'] == list(range(12,36))
    assert all(r['rows_bitwise_equal_after_silu']==[2810,2815] and r['weight_bytes']==95*2**20 for r in setup['gate_layers'])
    assert all(r['rows_bitwise_equal_after_silu']==[2810,2815] and r['weight_bytes']==0 for r in setup['compact_layers'])
    assert setup['gate_cache_mib'] == plan['fixed_gate_cache_mib'] == 1140
    assert setup['gate_cache_reduction_vs_23_mib'] == plan['gate_cache_reduction_vs_reference_mib'] == 1045
    packed_file = service/'w4a16_marlin_install.json'
    packed = read(packed_file)
    assert setup['marlin_install_sha256'] == digest(packed_file)
    assert packed['model_weights_sha256'] == result['model_weights_sha256'] and packed['trained_packed_weights_retained']
    assert packed['quantization'] == dict(weight_bits=4,activation_bits=16,group_size=128,integer_zero_points=True,fp32_reduce=True)
    assert digest(ROOT/packed['compiled_library']) == packed['compiled_library_sha256'] == launch['extra_sources_sha256'][packed['compiled_library']]
    projections = packed['projections']
    assert len({p['name'] for p in projections})==144
    assert Counter((p['k'],p['n']) for p in projections)=={(2560,6144):36,(4096,2560):36,(2560,19456):36,(9728,2560):36}
    assert all(p['all_packed_nibbles_verified']==p['k']*p['n'] and p['group_zeros_scales_verified']==p['k']*p['n']//128
               for p in projections)
    errors = [test for p in projections for test in p['numeric_checks']]
    assert len(errors)==432 and all(math.isfinite(t['max_abs']) and math.isfinite(t['relative_l2']) for t in errors)
    assert packed['extra_resident_bytes']==plan['memory_budget']['marlin_bytes']==1888727040
    assert setup['combined_bytes']==1140*2**20+packed['extra_resident_bytes']
    assert result['sampled_whole_card_peak_mib'] <= plan['memory_budget']['card_mib']
    evidence = []
    actual_decode = actual_gate = actual_compact = 0
    for index in range(result['timing_navigation_first_actual_request'], result['timing_end_exclusive']):
        timing = read(service/f'timing_{index:03d}.json')
        path = service/f'w4a16_combo12_request_{index:04d}.json'
        row = read(path)
        assert timing['index']==row['index']==index
        prefill = [step['rows'] for step in timing['steps'] if step['phase']=='prefill']
        decode = [step for step in timing['steps'] if step['phase']=='decode']
        assert all(step['rows']==1 and step['execution_mode']=='replay' for step in decode)
        assert row['actual_decode_replays']==len(decode) and row['captured_marlin_decode_projections']==144
        long_prefills = sum(1759<=m<=3072 for m in prefill)
        fused, compact = 12*long_prefills, 24*long_prefills
        total = 144*len(prefill)
        assert row['selected_dense_gate_projections']==fused and row['compact_silu_after_native_gate']==compact
        assert row['all_prefill_projections']==total and row['native_prefill_projections']==total-fused
        actual_decode += len(decode)
        actual_gate += fused
        actual_compact += compact
        evidence.append(dict(index=index,source=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                             prefill_rows=prefill,native_prefill_projections=total-fused,
                             selected_gate_projections=fused,native_gate_compact_silu=compact,
                             decode_graph_replays=len(decode)))
    assert len(evidence)==result['actual_model_calls'] and actual_gate>0 and actual_decode>0
    return dict(setup_sha256=digest(installation), active_gate_backend=setup['active_gate_backend'],
                combined_resident_mib=setup['combined_bytes']/2**20, gate_cache_reduction_vs_23_mib=1045,
                actual_gate_projections=actual_gate, actual_native_gate_compact_silu=actual_compact,
                actual_decode_replays=actual_decode, max_decode_vector_relative_l2=max(t['relative_l2'] for t in errors),
                formal_request_receipts=evidence)
