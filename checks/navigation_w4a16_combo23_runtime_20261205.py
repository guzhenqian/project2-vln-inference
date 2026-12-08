"""Marlin Decode, 23 long fused gate/up layers and 13 native long MLPs with compact SiLU output."""
from navigation_stage2_common import digest,read


SELECTION='logs/navigation_w4a16_latency_20261205/combo23_gate_selection_v1.json'


def install():
    import navigation_w4a16_repair_kernels as repair
    native=repair.install_for_model
    def combined(model):
        original=native(model)
        bind(model,original)
        return original
    repair.install_for_model=combined


def bind(model,baseline):
    import navigation_w4a16_gate_routes_20261205 as gates
    import navigation_w4a16_marlin_runtime_20261205 as marlin
    extra=23*gates.MIB_PER_GATE*2**20+1888727040
    plan,mem=gates.check_budget(model,SELECTION,extra)
    assert plan['layers']==list(range(23)) and plan['native_compact_layers']==list(range(23,36))
    state=gates.prepare(model,plan)
    # Marlin dispatches its Prefill fallback through the gate handler installed above.
    # Its single-token Decode path bypasses that handler and retains the original weight semantics.
    marlin.bind(model,baseline)
    run=model._fix_dir
    packed=read(run/'w4a16_marlin_install.json')
    assert packed['extra_resident_bytes']==plan['memory_budget']['marlin_bytes']
    evidence=gates.install_evidence(model,baseline,state,SELECTION,mem)
    evidence.update(marlin_cache_mib=packed['extra_resident_mib'],combined_bytes=extra,
                    marlin_install_sha256=digest(run/'w4a16_marlin_install.json'))
    writer=model._fix_write
    writer('w4a16_combo23_install.json',evidence)

    def write_routes(name,record):
        if name.startswith('w4a16_marlin_request_'):
            # The inherited fallback counter measures all Prefill projections.
            total=record['native_prefill_projections']
            record={**record,'all_prefill_projections':total,
                    'native_prefill_projections':total-state.fused_calls,
                    'selected_dense_gate_projections':state.fused_calls,
                    'compact_silu_after_native_gate':state.compact_calls}
            name=name.replace('w4a16_marlin_request_','w4a16_combo23_request_',1)
        return writer(name,record)
    model._fix_write=write_routes
    previous=model._fix_flush
    def flush():
        result=previous()
        state.fused_calls=state.compact_calls=0
        return result
    model._fix_flush=flush
