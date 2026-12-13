"""Keep the native Prefill and use asymmetric U4 / FP16 Marlin only for single-token Decode."""
from pathlib import Path

from navigation_stage2_common import ROOT,digest,read


LIBRARY = 'tmp/w4a16_marlin_20261205/_C.abi3.so'


def verify_repack(qw,s,z,state):
    """Check each nibble and each group parameter without a full FP16 model expansion."""
    import torch
    w2,s2,z2,_,_,k,n=state
    positions=torch.arange(1024,device=qw.device)
    lane=positions//32
    position_in_eight=2*(positions%4)+(positions%8)//4
    row=2*(lane%4)+position_in_eight%2+8*((position_in_eight%4)//2)
    col=lane//4+8*(position_in_eight//4)
    tiled_index=256*((positions%32)//8)+16*row+col
    assert tiled_index.unique().numel()==1024
    shifts=torch.tensor([0,16,4,20,8,24,12,28],dtype=torch.int32,device=qw.device)
    packing_shifts=torch.arange(0,32,4,dtype=torch.int32,device=qw.device)
    for start in range(0,k,128):
        logical=((qw[start:start+128,:,None]>>shifts)&15).view(8,16,n//16,16)
        tiles=logical.transpose(1,2).reshape(-1,1024)[:,tiled_index].reshape(8,-1,8)
        expected=(tiles<<packing_shifts).sum(-1,dtype=torch.int32)
        if not torch.equal(expected,w2[start//16:(start+128)//16]):
            raise RuntimeError(f'Marlin weight reordering disagrees at K group {start//128}')
    if not torch.equal(s2.view(-1,8,8).transpose(1,2).reshape_as(s).view(torch.int16),s.view(torch.int16)):
        raise RuntimeError('Marlin scale group reordering disagrees')
    actual_z=((z2[...,None]>>shifts)&15).view(-1,8,8).transpose(1,2).reshape(k//128,n)
    reference_z=((z[...,None]>>shifts)&15).reshape(k//128,n)
    if not torch.equal(actual_z,reference_z):
        raise RuntimeError('Marlin zero-point group reordering disagrees')


def install():
    import navigation_w4a16_repair_kernels as repair
    native_install=repair.install_for_model

    def with_marlin(model):
        receipt=native_install(model)
        bind(model,receipt)
        return receipt

    repair.install_for_model=with_marlin


def bind(model,baseline):
    import torch
    import lmdeploy.pytorch.backends.cuda.awq_modules as backend
    import navigation_w4a16_marlin_20261205 as marlin
    import navigation_w4a16_repair_kernels as repair
    assert baseline['frozen'] and baseline['loaded_module_count']==144
    launch=read(model._fix_dir/'launch.json')
    assert launch['model_weights_sha256']==baseline['model_weights_sha256']
    for name in (Path(__file__).name,'navigation_w4a16_marlin_20261205.py'):
        assert launch['sources_sha256'][name]==digest(ROOT/'checks'/name)
    marlin.BINARY=ROOT/LIBRARY
    marlin.load()
    gen=torch.Generator(device='cuda').manual_seed(7)
    by_ptr,gates={},[]
    resident=0
    with torch.inference_mode():
        for name,module in model._awq_objects.items():
            qw,s,z=module.qweight,module.scales,module.qzeros
            state=marlin.prepare(qw,s,z)
            verify_repack(qw,s,z,state)
            packed,scales,zeros,_,workspace,k,n=state
            extra=sum(t.numel()*t.element_size() for t in (packed,scales,zeros,workspace))
            resident+=extra
            diffs=[]
            for _ in range(3):
                x=torch.randn((1,k),dtype=s.dtype,device=s.device,generator=gen)
                reference=repair.precision_linear(x,qw,s,z)
                y=marlin.forward(x,state)
                difference=y.float()-reference.float()
                if not torch.isfinite(difference).all():
                    raise RuntimeError(f'Marlin produced a nonfinite Decode probe for {name}')
                diffs.append(dict(max_abs=float(difference.abs().max()),
                                  relative_l2=float(difference.norm()/reference.float().norm().clamp_min(1e-8)),
                                  bit_differences=int((y.view(torch.int16)!=reference.view(torch.int16)).sum())))
            gates.append(dict(name=name,k=k,n=n,all_packed_nibbles_verified=k*n,group_zeros_scales_verified=s.numel(),
                              incremental_bytes=extra,numeric_checks=diffs))
            by_ptr[qw.data_ptr()]=state
    assert len(by_ptr)==144
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    model._fix_write('w4a16_marlin_install.json',dict(method=model._method,model_weights_sha256=launch['model_weights_sha256'],
        compiled_library=LIBRARY,compiled_library_sha256=marlin.BINARY_SHA256,operator='vLLM 0.6.6.post1 gptq_marlin_gemm U4',
        quantization=dict(weight_bits=4,activation_bits=16,group_size=128,integer_zero_points=True,fp32_reduce=True),
        trained_packed_weights_retained=True,extra_resident_bytes=resident,extra_resident_mib=resident/2**20,
        projections=gates))
    original=backend.wq_gemm_forward
    captured=set()
    prefill_calls=0

    def dispatch(x,qweight,qzeros,scales,w_bit=4,group_size=128,bias=None,out_features=0):
        nonlocal prefill_calls
        context=model.ctx_mgr.current_context()
        if not context.is_decoding:
            prefill_calls+=1
            return original(x,qweight,qzeros,scales,w_bit,group_size,bias,out_features)
        assert x.numel()==x.shape[-1] and w_bit==4 and group_size==128
        assert x.dtype==torch.float16 and out_features==scales.shape[1]
        ptr=qweight.data_ptr()
        if torch.cuda.is_current_stream_capturing():
            captured.add(ptr)
        y=marlin.forward(x.reshape(1,-1).contiguous(),by_ptr[ptr])
        if bias is not None:
            y=y+bias
        y=y.reshape(x.shape[:-1]+(out_features,))
        return y.unsqueeze(0) if y.ndim==2 else y

    backend.wq_gemm_forward=dispatch
    old_flush=model._fix_flush

    def flush():
        nonlocal prefill_calls
        if model._fix_steps:
            n_prefill=sum(s['phase']=='prefill' for s in model._fix_steps)
            n_decode=sum(s['phase']=='decode' and s['execution_mode']=='replay' for s in model._fix_steps)
            assert prefill_calls==144*n_prefill
            if n_decode:
                assert len(captured)==144
            model._fix_write(f'w4a16_marlin_request_{model._fix_index:04d}.json',
                             dict(index=model._fix_index,native_prefill_projections=prefill_calls,
                                  captured_marlin_decode_projections=len(captured),actual_decode_replays=n_decode))
        prefill_calls=0
        return old_flush()

    model._fix_flush=flush
