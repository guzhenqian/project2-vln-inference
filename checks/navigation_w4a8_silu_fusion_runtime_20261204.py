"""Independent exact FP16 SiLU/A8 handoff over frozen GM16 Decode and INT8 Prefill.

The activation carrier is consumed only by its guarded immediately-following
down projection. Decode retains the untouched native SiLU and GM16 graph.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from types import MethodType
import torch

from navigation_w4a8_decode_groupmajor_runtime_20261204 import W4A8DecodeCandidateModel as GMModel


def fusion_snapshot():
    from navigation_w4a8_silu_a8_fused_20261204 import _silu_a8
    keys=[]
    for device,entries in _silu_a8.cache.items():
        keys.extend(hashlib.sha256((str(device)+':'+str(key)).encode()).hexdigest() for key in entries)
    return dict(kernel='_silu_a8',count=len(keys),key_sha256=sorted(keys))


class W4A8DecodeCandidateModel(GMModel):
    def __init__(self,*args,**kwargs):
        self._silu_mode=os.environ['PROJECT2_W4A8_SILU_MODE']
        assert self._silu_mode in ('original','fused_silu_a8')
        self._silu_pending={};self._silu_calls=Counter();self._silu_down_calls=Counter()
        self._silu_request_start=Counter();self._silu_down_start=Counter()
        self._silu_numeric={};self._silu_ready=False
        super().__init__(*args,**kwargs)

    def _precision_evidence(self):
        return dict(super()._precision_evidence(),prefill_activation_route=self._silu_mode,
            silu_intermediate_rounding='explicit FP16 before original FP32 per-token A8 maxabs/RN',
            gm_decode_unchanged=True,prefill_integer_matmul_and_weights_unchanged=True)

    def _fix_write(self,filename,value):
        if filename in ('w4a8_decode_install.json','w4a8_opt_install.json'):
            value=dict(value,prefill_activation_route=self._silu_mode,
                original_prefill_activation_sequence_retained=self._silu_mode=='original',
                prefill_matmul_cache_unchanged=True,gm_decode_unchanged=True)
            if filename=='w4a8_decode_install.json':
                value['prefill_unchanged']=self._silu_mode=='original'
                value['prefill_gemm_unchanged']=True
        return super()._fix_write(filename,value)

    def _install_dispatch(self):
        super()._install_dispatch()
        import navigation_w4a8_silu_a8_fused_20261204 as fused
        import navigation_w4a8_opt_kernels_20261130 as layout
        from triton.runtime.jit import JITFunction
        assert self._decode_mode=='groupmajor_dp4a_bn16' and not self._decode_candidate_capture
        launch=json.loads((self._fix_dir/'launch.json').read_text())
        assert launch['prefill_mode']==self._silu_mode
        binding=launch['silu_fusion_micro_binding']
        for source,expected in binding['native_sources_sha256'].items():
            assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==expected
        named=dict(self.named_modules())
        down_objects={name:module for name,module in self._awq_objects.items() if name.endswith('.mlp.down_proj')}
        assert len(down_objects)==36
        self._silu_layer_names=set(down_objects)
        mlps={}
        for name,module in down_objects.items():
            mlp=named[name.rsplit('.',1)[0]]
            assert mlp.down_proj is module
            assert Path(mlp.forward.__func__.__code__.co_filename).resolve()==Path(binding['native_mlp_source']).resolve()
            assert module.qweight.shape[0]==9728 and module.scales.shape[1]==2560
            mlps[name]=mlp
        if self._silu_mode=='fused_silu_a8':
            with torch.inference_mode():
                device=next(iter(down_objects.values())).qweight.device
                for m in (17,701,2815):
                    gateup=torch.zeros((m,19456),device=device,dtype=torch.float16)
                    for verify in (False,True):
                        output=fused.quantize(gateup,emit_half=verify)
                        del output
                    del gateup
            torch.cuda.synchronize()
        self._silu_frozen_cache=fusion_snapshot()
        previous=JITFunction.cache_hook
        def reject_new_compile(**kwargs):
            if getattr(kwargs.get('fn'),'jit_function',None) is fused._silu_a8:
                raise RuntimeError('Frozen SiLU/A8 route rejected new compilation')
            return previous(**kwargs) if previous is not None else False
        JITFunction.cache_hook=reject_new_compile
        if self._silu_mode=='fused_silu_a8':
            def byte_finite(a,b):
                return bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()) and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
            for name,module in down_objects.items():
                activation=mlps[name].act_fn
                original_activation=activation.forward
                original_down=module.impl.forward
                def act_forward(act,gateup,_name=name,_original=original_activation):
                    context=self.ctx_mgr.current_context();assert context is not None
                    if context.is_decoding:
                        assert _name not in self._silu_pending
                        return _original(gateup)
                    assert not torch.cuda.is_current_stream_capturing() and _name not in self._silu_pending
                    flat=gateup.flatten(0,-2)
                    assert flat.is_contiguous() and flat.dtype==torch.float16 and flat.shape[1]==19456
                    verify=self._fix_index in (0,1)
                    if verify:
                        quantized,scales,half=fused.quantize(flat,emit_half=True)
                        reference_half=_original(gateup.clone()).flatten(0,-2).contiguous()
                        reference_q,reference_s=layout.quantize_activations(reference_half)
                        gate=dict(module=_name,half_bitwise_finite=byte_finite(half,reference_half),
                            a8_bitwise=byte_finite(quantized,reference_q),scale_bitwise_finite=byte_finite(scales,reference_s))
                        assert all(gate[key] for key in ('half_bitwise_finite','a8_bitwise','scale_bitwise_finite')), 'Actual MLP SiLU/A8 byte gate failed'
                        self._silu_numeric.setdefault(self._fix_index,[]).append(gate)
                    else:
                        quantized,scales=fused.quantize(flat)
                    carrier=gateup[...,:9728]
                    self._silu_pending[_name]=dict(quantized=quantized,scales=scales,rows=flat.shape[0],pointer=carrier.data_ptr())
                    self._silu_calls[_name]+=1
                    return carrier
                def down_forward(impl,x,qweight,scales,qzeros,bias=None,all_reduce=False,group=None,
                                 _name=name,_original=original_down):
                    context=self.ctx_mgr.current_context();assert context is not None
                    if context.is_decoding:
                        assert _name not in self._silu_pending
                        return _original(x,qweight,scales,qzeros,bias=bias,all_reduce=all_reduce,group=group)
                    assert not torch.cuda.is_current_stream_capturing() and not all_reduce and x.dtype==torch.float16
                    pending=self._silu_pending.pop(_name)
                    flat=x.flatten(0,-2)
                    assert flat.shape==(pending['rows'],9728) and x.data_ptr()==pending['pointer']
                    m,k=flat.shape;n=scales.shape[1]
                    representation,config=self._resolve(m,k,n)
                    assert representation=='expanded_nk'
                    self._opt_calls[('candidate_prefill',m,_name)]+=1
                    self._silu_down_calls[_name]+=1
                    output=layout.linear_from_quantized(pending['quantized'],pending['scales'],self._opt_prepared[(_name,representation)],config)
                    if bias is not None:output=output+bias
                    output=output.reshape(x.shape[:-1]+(impl.out_features,))
                    impl.calls+=1
                    return output.unsqueeze(0) if output.ndim==2 else output
                activation.forward=MethodType(act_forward,activation)
                module.impl.forward=MethodType(down_forward,module.impl)
        self._silu_ready=True
        self._fix_write('w4a8_silu_install.json',dict(mode=self._silu_mode,layer_count=36,layers=sorted(self._silu_layer_names),
            prefill_only=True,decode_mode='groupmajor_dp4a_bn16',decode_native_silu_unchanged=True,
            original_prefill_integer_matmul_and_cache_unchanged=True,new_persistent_weight_bytes=0,
            fp16_intermediate_rounding_preserved=True,activation_carrier='Guarded original gate_up first-half view; only matching down projection may consume prequantized handoff',
            actual_input_verification_indices=[0,1],numeric_checks='FP16 SiLU output, INT8 A8, FP32 row scale; all36 layers in both excluded shape smokes',
            new_core_cache=self._silu_frozen_cache,install_before_native_decode_capture=True,micro_binding=binding))

    def _fix_flush(self):
        if not self._fix_steps:
            return super()._fix_flush()
        index=self._fix_index
        prefills=sum(step['phase']=='prefill' for step in self._fix_steps)
        assert self._silu_ready and not self._silu_pending
        calls=self._silu_calls-self._silu_request_start
        downs=self._silu_down_calls-self._silu_down_start
        if self._silu_mode=='fused_silu_a8':
            assert set(calls)==set(downs)==self._silu_layer_names
            assert all(calls[name]==downs[name]==prefills for name in self._silu_layer_names)
        else:
            assert not calls and not downs
        assert fusion_snapshot()==self._silu_frozen_cache
        if self._silu_mode=='fused_silu_a8' and index in (0,1):
            numeric=self._silu_numeric.pop(index)
            assert len(numeric)==36 and {row['module'] for row in numeric}==self._silu_layer_names
            self._fix_write(f'w4a8_silu_numeric_{index:04d}.json',dict(index=index,excluded=True,passed=True,layer_count=36,layers=numeric))
        receipt=dict(index=index,mode=self._silu_mode,prefill_steps=prefills,fused_activation_layer_count=len(calls),
            prequantized_down_layer_count=len(downs),activation_calls=dict(calls),down_calls=dict(downs),
            no_pending_handoff=True,decode_fusion_calls=0,gm_decode_unchanged=True,prefill_integer_matmul_unchanged=True,
            compile_cache_unchanged=True,formal_extra_numeric_checks=False if index>=2 else self._silu_mode=='fused_silu_a8')
        super()._fix_flush()
        self._fix_write(f'w4a8_silu_execution_{index:03d}.json',receipt)
        self._silu_request_start=self._silu_calls.copy();self._silu_down_start=self._silu_down_calls.copy()
