"""Twelve fused long gate/up layers, 24 native compact activations, original Marlin Decode route."""
from navigation_stage2_common import digest, read


SELECTION = 'logs/navigation_w4a16_latency_20261205/combo12_gate_selection_v1.json'
FUSED_LAYERS = 12
MARLIN_BYTES = 1888727040


def install():
    import navigation_w4a16_repair_kernels as repair
    original_install = repair.install_for_model

    def install_model(model):
        baseline = original_install(model)
        bind(model, baseline)
        return baseline

    repair.install_for_model = install_model


def bind(model, baseline):
    import navigation_w4a16_gate_routes_20261205 as gates
    import navigation_w4a16_marlin_runtime_20261205 as marlin

    extra = FUSED_LAYERS*gates.MIB_PER_GATE*2**20 + MARLIN_BYTES
    plan, memory = gates.check_budget(model, SELECTION, extra)
    assert plan['layers'] == list(range(FUSED_LAYERS))
    assert plan['native_compact_layers'] == list(range(FUSED_LAYERS,36))
    assert plan['memory_budget']['marlin_bytes'] == MARLIN_BYTES
    state = gates.prepare(model, plan)
    marlin.bind(model, baseline)
    packing_file = model._fix_dir/'w4a16_marlin_install.json'
    packing = read(packing_file)
    assert packing['extra_resident_bytes'] == MARLIN_BYTES
    setup = gates.install_evidence(model, baseline, state, SELECTION, memory)
    setup.update(marlin_cache_mib=packing['extra_resident_mib'], combined_bytes=extra,
                 marlin_install_sha256=digest(packing_file),
                 gate_cache_reduction_vs_23_mib=plan['gate_cache_reduction_vs_reference_mib'])
    write_receipt = model._fix_write
    write_receipt('w4a16_combo12_install.json', setup)

    def record_outputs(name, receipt):
        if name.startswith('w4a16_marlin_request_'):
            total = receipt['native_prefill_projections']
            receipt = {**receipt, 'all_prefill_projections':total,
                       'native_prefill_projections':total-state.fused_calls,
                       'selected_dense_gate_projections':state.fused_calls,
                       'compact_silu_after_native_gate':state.compact_calls}
            name = name.replace('w4a16_marlin_request_', 'w4a16_combo12_request_', 1)
        return write_receipt(name, receipt)

    model._fix_write = record_outputs
    previous_flush = model._fix_flush

    def flush():
        result = previous_flush()
        state.fused_calls = state.compact_calls = 0
        return result

    model._fix_flush = flush
