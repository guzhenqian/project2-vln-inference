"""Selected long-Prefill MLP implementation; shared by the two separately frozen services."""
from contextvars import ContextVar
from types import SimpleNamespace

from navigation_stage2_common import ROOT,digest,read


LOW,HIGH=1759,3072
K,N=2560,19456
MIB_PER_GATE=95
CONFIG=(64,128,4,2)


def check_budget(model,selection,extra_bytes):
    import torch
    launch=read(model._fix_dir/'launch.json')
    assert launch['extra_sources_sha256'][selection]==digest(ROOT/selection)
    plan=read(ROOT/selection)
    assert plan['groups'][model._method]['selection']=='fused_interleaved'
    assert tuple(plan['groups'][model._method]['config'])==CONFIG and plan['groups'][model._method]['interleaved']
    assert plan['shape']==[K,N] and plan['qualified_rows']==[LOW,HIGH]
    budget=plan['memory_budget']
    free,total=torch.cuda.mem_get_info()
    needed=extra_bytes+(budget['hot_mib']+budget['reserve_mib'])*2**20
    if free<needed:
        raise MemoryError(f'Frozen layer plan requires {needed} free bytes including transient and visual reserve; {free} available')
    return plan,dict(cuda_free_before_mib=free/2**20,cuda_total_mib=total/2**20)


def prepare(model,plan):
    import torch
    import lmdeploy.pytorch.backends.cuda.awq_modules as awq
    import navigation_w4a16_fused_gate_20261205 as fusion
    import navigation_w4a16_repair_kernels as repair
    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
    from navigation_w4a16_latency_kernel_20261205 import materialize_kn
    layers=set(plan['layers'])
    compact=set(plan['native_compact_layers'])
    assert not layers & compact and layers|compact==set(range(36))
    original=awq.wq_gemm_forward
    native_context=ContextVar('w4a16_selected_mlp_gate',default=None)
    rng=torch.Generator(device='cuda').manual_seed(7)
    state=SimpleNamespace(fused_calls=0,compact_calls=0,gate_layers=[],compact_layers=[])
    caches={}

    def eligible(x):
        m=x.numel()//x.shape[-1]
        return LOW<=m<=HIGH and not model.ctx_mgr.current_context().is_decoding

    with torch.inference_mode():
        for layer_index in sorted(layers|compact):
            mlp=model.language_model.layers[layer_index].mlp
            module=mlp.gate_up_proj
            q,s,z=module.qweight,module.scales,module.qzeros
            assert (q.shape[0],s.shape[1])==(K,N) and module.bias is None
            ptr=q.data_ptr()
            if layer_index in layers:
                w=fusion.interleave(materialize_kn(q,s,z),CONFIG[1]//2)
                assert w.numel()*w.element_size()==MIB_PER_GATE*2**20 and ptr not in caches
                caches[ptr]=w
            for m in (2810,2815):
                x=torch.randn((m,K),device=q.device,dtype=torch.float16,generator=rng)*.1
                gu=repair.precision_linear(x,q,s,z)
                if layer_index in layers:
                    actual=fusion.run(x,caches[ptr],s,z,CONFIG,interleaved=True,packed=False)
                else:
                    actual=silu_and_mul(gu)
                expected=silu_and_mul(gu,out=gu[:,:N//2])
                if not actual.is_contiguous() or not torch.equal(actual.view(torch.int16),expected.view(torch.int16)):
                    raise RuntimeError(f'Post-SiLU data or layout gate failed at layer {layer_index}, M={m}')
                del x,gu,actual,expected
            if layer_index in layers:
                state.gate_layers.append(dict(layer=layer_index,rows_bitwise_equal_after_silu=[2810,2815],
                                              weight_bytes=MIB_PER_GATE*2**20))
                native_mlp=mlp.forward
                # Keep all module call hooks. Only this MLP's own paired call receives an activated output.
                def selected_mlp(x,mlp=mlp,ptr=ptr,native=native_mlp):
                    if not eligible(x):
                        return native(x)
                    active=native_context.set(ptr)
                    try:
                        activated=mlp.gate_up_proj(x)
                    finally:
                        native_context.reset(active)
                    assert activated.shape[-1]==N//2
                    return mlp.down_proj(activated)
                mlp.forward=selected_mlp
            else:
                state.compact_layers.append(dict(layer=layer_index,rows_bitwise_equal_after_silu=[2810,2815],
                                                 weight_bytes=0))
                original_act=mlp.act_fn.forward
                def compact_activation(gu,native=original_act):
                    if not eligible(gu):
                        return native(gu)
                    flat=gu.flatten(0,-2)
                    out=silu_and_mul(flat)
                    state.compact_calls+=1
                    return out.reshape(gu.shape[:-1]+(N//2,))
                mlp.act_fn.forward=compact_activation
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    def projection(x,qweight,qzeros,scales,w_bit=4,group_size=128,bias=None,out_features=0):
        ptr=qweight.data_ptr()
        if native_context.get()!=ptr:
            return original(x,qweight,qzeros,scales,w_bit,group_size,bias,out_features)
        assert ptr in caches and w_bit==4 and group_size==128 and bias is None and out_features==N
        flat=x.flatten(0,-2).contiguous()
        y=fusion.run(flat,caches[ptr],scales,qzeros,CONFIG,interleaved=True,packed=False)
        state.fused_calls+=1
        y=y.reshape(x.shape[:-1]+(N//2,))
        return y.unsqueeze(0) if y.ndim==2 else y

    awq.wq_gemm_forward=projection
    return state


def install_evidence(model,baseline,state,selection,mem):
    import torch
    return dict(method=model._method,selection=selection,selection_sha256=digest(ROOT/selection),
                weights_sha256=baseline['model_weights_sha256'],original_w4_retained=True,
                active_gate_backend=dict(backend='fused',config=CONFIG,interleaved=True),
                gate_layers=state.gate_layers,compact_layers=state.compact_layers,
                gate_cache_mib=len(state.gate_layers)*MIB_PER_GATE,**mem,
                cuda_free_after_mib=torch.cuda.mem_get_info()[0]/2**20)
