"""Install the measured W4A4 table after baseline synthetic verification, before graph capture."""
from collections import Counter
import shutil
from types import MethodType

from navigation_stage2_common import ROOT, digest, read


def install(directory, group, arm, selection_path):
    import torch
    from triton.runtime.jit import JITFunction
    import navigation_precision_repair_kernels as old
    from navigation_precision_repair_runtime import PrecisionRepairModel, WB, AB
    import navigation_w4a4_fast_20261206 as fast

    assert (WB,AB)==(4,4) and arm in ('prefill','kernel','combined')
    table=read(selection_path)
    assert all(digest(ROOT/'checks'/name)==value for name,value in table['kernel_sources'].items())
    snapshot=directory/'w4a4_native_sources'
    snapshot.mkdir()
    for name,wanted in table['native_files'].items():
        file=ROOT/name
        assert file in (fast.SOURCE,fast.LIB) and digest(file)==wanted
        shutil.copyfile(file,snapshot/file.name)
        assert digest(snapshot/file.name)==wanted
    choice=table['models'][group]
    configs={(s['m'],s['k'],s['n']):s['config'] for s in choice['shapes']}
    layouts={(s['k'],s['n']):s['layout'] for s in choice['shapes']}
    assert all(s['layout']==layouts[s['k'],s['n']] for s in choice['shapes'])
    native_forward=PrecisionRepairModel.forward
    native_flush=PrecisionRepairModel._fix_flush
    state={}

    def setup(model):
        assert model._fix_execution_verified and not torch.cuda.is_current_stream_capturing()
        assert read(directory/'launch.json')['model_weights_sha256']==choice['weights_sha256']
        objects=model._awq_objects
        geometries={(o.qweight.shape[0],o.scales.shape[1]) for o in objects.values()}
        assert len(objects)==144 and len(geometries)==4
        assert set(configs)=={(m,k,n) for k,n in geometries for m in (1,16,17,701,2815)}
        assert any(c for (m,k,n),c in configs.items() if m>=17), 'No measured Prefill improvement'
        caches={}
        verified={}
        for name,module in objects.items():
            k,n=module.qweight.shape[0],module.scales.shape[1]
            active=any(c is not None for (m,kk,nn),c in configs.items() if (kk,nn)==(k,n))
            if not active:
                continue
            weight=fast.prepare_weight(module.qweight,module.scales,module.qzeros,layouts[k,n])
            caches[name]=weight
            if (k,n) in verified:
                continue
            numeric=[]
            generator=torch.Generator(device=module.qweight.device).manual_seed(17)
            for m in (1,16,17,701,2815):
                c=configs[(m,k,n)]
                if c is None:
                    continue
                x=torch.randn((m,k),dtype=torch.float16,device=weight.weight.device,generator=generator)
                baseline=old.precision_linear(x,module.qweight,module.scales,module.qzeros,4,4)
                out=fast.linear(x,weight,c)
                if not torch.equal(out.view(torch.int16),baseline.view(torch.int16)):
                    raise ValueError(f'Loaded projection failed exact FP16 gate at {(name,m,k,n)}')
                numeric.append(dict(rows=m,exact_fp16_bits=True,config=c))
                del x,baseline,out
            verified[k,n]=dict(module=name,k=k,n=n,checks=numeric)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        frozen=fast.cache_keys()
        previous=JITFunction.cache_hook
        def reject_cold(**kwargs):
            if getattr(kwargs.get('fn'),'jit_function',None) in (fast._activation_bytes,fast._activation_packed,fast._projection,fast._single_token):
                raise RuntimeError('W4A4 online compilation after fixed-shape warmup')
            return previous(**kwargs) if previous else False
        JITFunction.cache_hook=reject_cold
        captures={}
        calls=Counter()
        names=set(objects)
        for name,module in objects.items():
            base=module.impl.forward
            k,n=module.qweight.shape[0],module.scales.shape[1]
            local={m:configs[m,k,n] for m in (1,16,17,701,2815)}
            def dispatch(impl,x,qweight,scales,qzeros,bias=None,all_reduce=False,group=None,
                         _base=base,_name=name,_configs=local,_weight=caches.get(name)):
                context=model.ctx_mgr.current_context()
                assert context is not None and not all_reduce
                flat=x.flatten(0,-2).contiguous()
                rows=flat.shape[0]
                decode=bool(context.is_decoding)
                if decode and rows!=1:
                    raise ValueError('Decode requires exactly one row at batch 1')
                cfg=None if decode and arm=='prefill' else _configs[fast.representative(rows)]
                route=_weight.layout if cfg else 'baseline'
                if decode:
                    if torch.cuda.is_current_stream_capturing():
                        captures[_name]=route
                else:
                    calls[_name,route]+=1
                if cfg is None:
                    return _base(x,qweight,scales,qzeros,bias=bias,all_reduce=all_reduce,group=group)
                out=fast.linear(flat,_weight,cfg)
                if bias is not None:
                    out=out+bias
                out=out.reshape(x.shape[:-1]+(impl.out_features,))
                impl.calls+=1
                return out.unsqueeze(0) if out.ndim==2 else out
            module.impl.forward=MethodType(dispatch,module.impl)
        state.update(captures=captures,calls=calls,names=names,frozen=frozen)
        model._fix_write('w4a4_kernel_install.json',dict(
            selection_sha256=digest(selection_path), weights_sha256=choice['weights_sha256'],
            warmup_baseline_verified=True,projected_modules=len(names),cached_modules=len(caches),
            additional_weight_bytes=sum(w.additional_resident_bytes for w in caches.values()),
            loaded_projection_gates=list(verified.values()),frozen_specializations={k:len(v) for k,v in frozen.items()},
            original_packed_weight_retained=True,layout_module_counts=dict(Counter(w.layout for w in caches.values())),
            cache_bytes_by_layout={layout:sum(w.additional_resident_bytes for w in caches.values() if w.layout==layout)
                                   for layout in set(layouts.values())},
            activation_recipe='per token per 128 channels, q in [-7,7], exact group scales',
            temporary_activation_storage='signed bytes for expanded_nk, packed signed nibbles for packed_mma',
            tensorcore_mma='expanded_nk uses signed byte dot; packed_mma uses S4 x U4 dot plus exact group-zero correction',
            native_int4_mma=any(w.layout=='packed_mma' for w in caches.values()),native_sass_ops=table['native_sass_ops'],
            decode_graph_capture='read per-request receipt for actual routes'))

    def forward(model,*args,**kwargs):
        first=not model._fix_execution_verified
        value=native_forward(model,*args,**kwargs)
        if first:
            assert not state
            setup(model)
        return value

    def flush(model):
        if not model._fix_steps:
            # Synthetic startup may execute before the first actual request.
            if state:
                state['calls'].clear()
            return native_flush(model)
        steps=model._fix_steps
        pre=[s for s in steps if s['phase']=='prefill']
        assert len(pre)==1 and state and fast.cache_keys()==state['frozen']
        calls=state['calls']
        assert {name for name,route in calls}==state['names'] and set(calls.values())=={1}
        capture=state['captures']
        assert set(capture)==state['names'] and any(s.get('execution_mode')=='replay' for s in steps)
        receipt=dict(index=model._fix_index,prefill_rows=pre[0]['rows'],
            prefill_modules_by_route=dict(Counter(route for name,route in calls)),
            captured_decode_modules_by_route=dict(Counter(capture.values())),
            actual_decode_forwards=sum(s['phase']=='decode' for s in steps),
            cache_keys_unchanged=True,prefill_executed_modules=len(calls))
        native_flush(model)
        model._fix_write(f'w4a4_kernel_request_{receipt["index"]:04d}.json',receipt)
        calls.clear()

    PrecisionRepairModel.forward=forward
    PrecisionRepairModel._fix_flush=flush
