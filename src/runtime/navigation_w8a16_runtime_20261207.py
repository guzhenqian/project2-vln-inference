"""Install W8/FP16 projection paths after the original checkpoint and engine gates."""
from collections import Counter
from types import MethodType


def install(directory, arm):
    import torch
    from triton.runtime.jit import JITFunction
    import navigation_precision_repair_kernels as old
    import navigation_w8a16_kernels_20261207 as fast
    from navigation_precision_repair_runtime import PrecisionRepairModel, WB, AB

    assert (WB, AB) == (8, 16)
    original = arm in ('baseline', 'vision')
    backend = 'blas' if arm in ('blas', 'blas_gemv') else 'tiled'
    native_forward = PrecisionRepairModel.forward
    native_flush = PrecisionRepairModel._fix_flush
    calls, captures = Counter(), {}

    def setup(model):
        objects = model._awq_objects
        shapes = {(v.qweight.shape[0], v.scales.shape[1]) for v in objects.values()}
        assert len(objects) == 144 and len(shapes) == 4 and model._fix_execution_verified
        receipt = dict(arm=arm, modules=len(objects), geometries=sorted(shapes),
                       original_packed_weights=True, activation_dtype='float16', scratch_bytes=0)
        if original:
            model._fix_write('w8a16_install.json', receipt)
            return
        if backend == 'blas':
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        scratch = next(iter(objects.values())).scales.new_empty(max(k*n for k,n in shapes))
        receipt.update(scratch_bytes=scratch.numel()*scratch.element_size(), prefill=backend,
                       single_token='gemv' if arm=='blas_gemv' else 'original')
        checked = {}
        for name, layer in objects.items():
            qw, s, qz = layer.qweight, layer.scales, layer.qzeros
            k, n = qw.shape[0], s.shape[1]
            if (k,n) in checked:
                continue
            dense = fast.weight(qw,qz,s,scratch)
            ii=torch.tensor([0,1,126,127,128,k-2,k-1],device=s.device)
            jj=torch.tensor([0,1,2,3,4,5,n-2,n-1],device=s.device)
            col=jj[None,:]//4
            shift=(jj[None,:]%4)*8
            expected=((((qw[ii[:,None],col]>>shift)&255)-((qz[ii[:,None]//128,col]>>shift)&255)).half()
                      *s[ii[:,None]//128,jj[None,:]])
            assert torch.equal(dense[ii[:,None],jj[None,:]].view(torch.int16),expected.view(torch.int16))
            gen=torch.Generator(device=s.device).manual_seed(17)
            numeric=[]
            for m in ((1,) if arm=='blas_gemv' else ())+(17,701,2815,2816):
                x=torch.randn((m,k),device=s.device,dtype=torch.float16,generator=gen)
                ref=old.precision_linear(x,qw,s,qz,8,16)
                val=fast.decode(x,qw,qz,s) if m==1 else fast.prefill(x,qw,qz,s,scratch,backend)
                delta=(ref.float()-val.float()).abs()
                relative=(delta.max()/ref.abs().max().clamp_min(1e-7)).item()
                assert relative < .005, (name,m,relative)
                numeric.append(dict(rows=m,exact_bits=torch.equal(ref.view(torch.int16),val.view(torch.int16)),max_relative_to_peak=relative))
                del x,ref,val,delta
            checked[k,n]=dict(layer=name,k=k,n=n,checks=numeric)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        previous = JITFunction.cache_hook
        def guard(**kwargs):
            if getattr(kwargs.get('fn'),'jit_function',None) in (fast._unpack,fast._dense,fast._gemv):
                raise RuntimeError('Unregistered W8A16 specialization')
            return previous(**kwargs) if previous else False
        JITFunction.cache_hook=guard
        for name, layer in objects.items():
            base=layer.impl.forward
            def dispatch(impl,x,qweight,scales,qzeros,bias=None,all_reduce=False,group=None,_base=base,_name=name):
                context=model.ctx_mgr.current_context()
                assert context is not None and not all_reduce
                flat=x.flatten(0,-2).contiguous()
                decode=bool(context.is_decoding)
                use_decode=decode and arm=='blas_gemv'
                use_prefill=not decode and flat.shape[0]>16
                if decode:
                    assert flat.shape[0]==1
                    if torch.cuda.is_current_stream_capturing():
                        captures[_name]='gemv' if use_decode else 'original'
                else:
                    calls[_name,backend if use_prefill else 'original']+=1
                if not (use_prefill or use_decode):
                    return _base(x,qweight,scales,qzeros,bias=bias,all_reduce=all_reduce,group=group)
                value=(fast.decode(flat,qweight,qzeros,scales) if use_decode else
                       fast.prefill(flat,qweight,qzeros,scales,scratch,backend))
                if bias is not None:
                    value=value+bias
                value=value.reshape(x.shape[:-1]+(impl.out_features,))
                impl.calls+=1
                return value.unsqueeze(0) if value.ndim==2 else value
            layer.impl.forward=MethodType(dispatch,layer.impl)
        receipt['loaded_weight_checks']=list(checked.values())
        model._fix_write('w8a16_install.json',receipt)

    def forward(model,*args,**kwargs):
        first=not model._fix_execution_verified
        value=native_forward(model,*args,**kwargs)
        if first:
            setup(model)
        return value

    def flush(model):
        if not model._fix_steps:
            calls.clear()
            return native_flush(model)
        steps=model._fix_steps
        pre=[s for s in steps if s['phase']=='prefill']
        assert len(pre)==1 and len(calls)==144 and set(calls.values())=={1}
        assert len(captures)==144 and any(s.get('execution_mode')=='replay' for s in steps)
        item=dict(index=model._fix_index,prefill_rows=pre[0]['rows'],prefill=dict(Counter(r for _,r in calls)),
                  decode=dict(Counter(captures.values())),actual_decode_forwards=sum(s['phase']=='decode' for s in steps))
        native_flush(model)
        model._fix_write(f'w8a16_route_{item["index"]:04d}.json',item)
        calls.clear()

    PrecisionRepairModel.forward=forward
    if not original:
        PrecisionRepairModel._fix_flush=flush
