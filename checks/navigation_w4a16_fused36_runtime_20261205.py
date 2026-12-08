"""All-layer exact long-Prefill MLP fusion; preserve the existing Decode graph."""
SELECTION='logs/navigation_w4a16_latency_20261205/fused36_gate_selection_v1.json'


def install():
    import navigation_w4a16_repair_kernels as repair
    native=repair.install_for_model
    def full_prefill(model):
        original=native(model)
        bind(model,original)
        return original
    repair.install_for_model=full_prefill


def bind(model,baseline):
    import torch
    import lmdeploy.pytorch.backends.cuda.awq_modules as awq
    import navigation_w4a16_gate_routes_20261205 as gates
    extra=36*gates.MIB_PER_GATE*2**20
    plan,mem=gates.check_budget(model,SELECTION,extra)
    assert plan['layers']==list(range(36)) and plan['native_compact_layers']==[]
    state=gates.prepare(model,plan)
    handler=awq.wq_gemm_forward
    captured=set()
    prefill_count=0
    def dispatch(x,qweight,qzeros,scales,w_bit=4,group_size=128,bias=None,out_features=0):
        nonlocal prefill_count
        if model.ctx_mgr.current_context().is_decoding:
            assert x.numel()==x.shape[-1]
            if torch.cuda.is_current_stream_capturing():
                captured.add(qweight.data_ptr())
        else:
            prefill_count+=1
        return handler(x,qweight,qzeros,scales,w_bit,group_size,bias,out_features)
    awq.wq_gemm_forward=dispatch
    installed=gates.install_evidence(model,baseline,state,SELECTION,mem)
    installed.update(decode='frozen_native',decode_weight_cache_bytes=0,combined_bytes=extra)
    model._fix_write('w4a16_fused36_install.json',installed)
    previous=model._fix_flush
    def flush():
        nonlocal prefill_count
        if model._fix_steps:
            n_prefill=sum(s['phase']=='prefill' for s in model._fix_steps)
            replays=sum(s['phase']=='decode' and s['execution_mode']=='replay' for s in model._fix_steps)
            assert prefill_count==144*n_prefill and (not replays or len(captured)==144)
            model._fix_write(f'w4a16_fused36_request_{model._fix_index:04d}.json',
                             dict(index=model._fix_index,all_prefill_projections=prefill_count,
                                  selected_dense_gate_projections=state.fused_calls,
                                  native_prefill_projections=prefill_count-state.fused_calls,
                                  captured_native_decode_projections=len(captured),actual_decode_replays=replays))
        state.fused_calls=state.compact_calls=prefill_count=0
        return previous()
    model._fix_flush=flush
