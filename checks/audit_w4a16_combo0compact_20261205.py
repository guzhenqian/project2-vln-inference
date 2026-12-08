"""Verify the 36 native W4 gates, compact activation writes and Marlin replays on the same actual requests."""
from audit_w4a16_marlin_20261205 import audit_marlin
from navigation_stage2_common import ROOT, digest, read


def audit_combo0compact(directory, result):
    service = directory / 'service'
    setup_file = service / 'w4a16_combo0compact_install.json'
    setup = read(setup_file)
    launch = read(service / 'launch.json')
    selection_file = ROOT / setup['selection']
    plan = read(selection_file)
    assert digest(selection_file) == setup['selection_sha256'] == launch['extra_sources_sha256'][setup['selection']]
    assert digest(ROOT / plan['reference_selection']) == plan['reference_selection_sha256']
    assert plan['reference_variant'] == 'marlin_visual_miss_wide_fast'
    assert plan['qualified_rows'] == [1759, 3072] and plan['activation'] == 'native_silu_and_mul_contiguous'
    assert setup['weights_sha256'] == result['model_weights_sha256'] and setup['original_w4_retained']
    assert setup['gate_layers'] == plan['layers'] == []
    assert setup['active_gate_backend'] == 'native_w4_projection_contiguous_silu'
    assert [record['layer'] for record in setup['compact_layers']] == plan['native_compact_layers'] == list(range(36))
    assert all(record['rows_bitwise_equal_after_silu'] == [2810, 2815] and record['weight_bytes'] == 0
               for record in setup['compact_layers'])
    assert setup['gate_cache_mib'] == plan['fixed_gate_cache_mib'] == 0
    assert result['sampled_whole_card_peak_mib'] <= plan['memory_budget']['card_mib']

    marlin = audit_marlin(directory, result)
    assert marlin['install_sha256'] == setup['marlin_install_sha256'] and marlin['sampled_projection_vectors'] == 432
    packed = read(ROOT / marlin['install_source'])
    assert packed['compiled_library_sha256'] == launch['extra_sources_sha256'][packed['compiled_library']]
    assert setup['combined_bytes'] == packed['extra_resident_bytes'] == plan['memory_budget']['marlin_bytes'] == 1888727040
    receipts = []
    compact = 0
    for core in marlin['formal_request_receipts']:
        index = core['index']
        source = service / f'w4a16_combo0compact_request_{index:04d}.json'
        row = read(source)
        timing = read(service / f'timing_{index:03d}.json')
        prefills = [step['rows'] for step in timing['steps'] if step['phase'] == 'prefill']
        eligible = sum(1759 <= m <= 3072 for m in prefills)
        assert timing['index'] == row['index'] == index and row['prefill_rows'] == prefills
        assert row['compact_calls_by_layer'] == [eligible] * 36
        assert row['compact_silu_after_native_gate'] == 36 * eligible and row['selected_dense_gate_projections'] == 0
        compact += 36 * eligible
        receipts.append(dict(index=index, source=source.relative_to(ROOT).as_posix(), sha256=digest(source),
                             marlin_request=core['source'], marlin_sha256=core['sha256'], prefill_rows=prefills,
                             native_prefill_projections=core['native_prefill_projections'], selected_gate_projections=0,
                             native_gate_compact_silu=36*eligible, decode_graph_replays=core['actual_decode_replays']))
    assert compact > 0 and len(receipts) == result['actual_model_calls']
    return dict(setup_sha256=digest(setup_file), active_gate_backend=setup['active_gate_backend'], gate_cache_mib=0,
                combined_resident_mib=setup['combined_bytes']/2**20, actual_gate_projections=0,
                actual_native_gate_compact_silu=compact, actual_decode_replays=marlin['actual_decode_replays'],
                max_decode_vector_relative_l2=marlin['max_relative_l2'], formal_request_receipts=receipts)
