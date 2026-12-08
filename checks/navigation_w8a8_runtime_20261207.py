"""Native W8 loader with audited A8 projections; layout conversion before graph capture."""
import os
import torch
from lmdeploy.pytorch.backends.awq_modules import LinearW4A16Impl
from lmdeploy.pytorch.backends.cuda.awq_modules import AwqLinearW4A16Builder
import navigation_stage2_runtime as stage2
from navigation_precision_guard import inspect_awq_modules, validate_config
from navigation_w4a16_fix_runtime import W4A16FixModel
import navigation_w8a8_kernels_20261207 as kernels

ARM=os.environ['PROJECT2_W8A8_ARM']
MODE={'baseline':'base','vision':'base','kernel':'tuned','combined':'tuned','wide':'wide'}[ARM]
stage2.validate_config,stage2.inspect_awq_modules=validate_config,inspect_awq_modules


class NavigationPrecisionImpl(LinearW4A16Impl):
    def __init__(self,in_features,out_features,w_bit,group_size):
        assert w_bit==8 and group_size==128
        self.in_features,self.out_features=in_features,out_features
        self.calls=0

    def forward(self,x,qweight,scales,qzeros,bias=None,all_reduce=False,group=None):
        assert not all_reduce
        out=kernels.linear(x.flatten(0,-2).contiguous(),self.weight,qzeros.view(torch.uint8),scales,MODE)
        self.calls+=1
        if bias is not None:
            out=out+bias
        out=out.reshape(x.shape[:-1]+(self.out_features,))
        return out.unsqueeze(0) if out.ndim==2 else out


AwqLinearW4A16Builder.build=staticmethod(lambda in_features,out_features,w_bit,group_size,bias=False,dtype=None:
    NavigationPrecisionImpl(in_features,out_features,w_bit,group_size))


def check_geometry(qw,z,s):
    k,n=qw.shape[0],s.shape[1]
    w=qw.view(torch.uint8)
    t=kernels.layout(qw) if MODE!='base' else None
    gen=torch.Generator(device=qw.device).manual_seed(37)
    for m in (1,16,17,701,2815,2816):
        x=torch.randn((m,k),generator=gen,device=qw.device,dtype=torch.float16)
        base=kernels.linear(x,w,z,s,'base')
        if t is not None:
            opt=kernels.linear(x,t,z,s,MODE)
            assert torch.equal(base.view(torch.int16),opt.view(torch.int16)),(m,k,n,'different FP16 output bits')
        if m in (1,701):
            cols=[0,n//2,n-1]
            row=x[0].float().cpu()
            act_scale=(row.abs().max()*(1./127)).clamp_min(1e-8)
            aq=(row/act_scale).round().clamp(-127,127).to(torch.int32)
            diff=w[:,cols].cpu().to(torch.int32).reshape(-1,128,3)-z[:,cols].cpu().int()[:,None,:]
            products=(aq.view(-1,128,1)*diff).sum(1)
            ref=(products.double()*s[:,cols].cpu().double()).sum(0)*act_scale.double()
            torch.testing.assert_close(base[0,cols].cpu().double(),ref,rtol=.001,atol=.001)
    return dict(k=k,n=n,rows=[1,16,17,701,2815,2816],integer_reference=True,checked_mode=MODE)


class W8A8Model(W4A16FixModel):
    def _precision_evidence(self):
        return dict(algorithm=self._method,weight_bits=8,activation_bits=8,integer_compute_bits=8,
                    activation_recipe='dynamic_per_token_symmetric_maxabs_narrow_range',intermediate_dtype='float16',
                    asymmetric_group_size=128,kernel=MODE)

    def _fix_before_step(self,kwargs):
        if kwargs.get('pixel_values') is not None and self._fix_index>=1:
            self._fix_seen_inputs.add(kwargs['input_ids'].numel())
        return super()._fix_before_step(kwargs)

    def forward(self,*args,**kwargs):
        first=not self._fix_execution_verified
        if first:
            from triton.runtime.jit import JITFunction
            from navigation_precision_repair_kernels import _quantize_a8_rows,_reduce_splits
            assert self._awq_loaded_weights==self._awq_expected_weights and len(self._awq_objects)==144
            seen={}
            for mod in self._awq_objects.values():
                qw,z,s=mod.qweight,mod.qzeros.view(torch.uint8),mod.scales
                k,n=qw.shape[0],s.shape[1]
                if (k,n) not in seen:
                    seen[k,n]=check_geometry(qw,z,s)
                raw=qw.view(torch.uint8)
                if MODE=='base':
                    mod.impl.weight=raw
                else:
                    transformed=kernels.layout(qw)
                    dest=qw.view(torch.int8).view(n,k)
                    dest.copy_(transformed)
                    mod.impl.weight=dest
                    del transformed
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._fix_write('w8a8_install.json',dict(arm=ARM,mode=MODE,modules=144,geometries=list(seen.values()),
                original_checkpoint_unchanged=True,repacked_in_loaded_storage=MODE!='base',additional_resident_weight_bytes=0,
                arithmetic='sum over K128 of int32 dot(A8,W8-128) + (128-zero)*sum(A8), group scale then token scale'))
            old_hook=JITFunction.cache_hook
            def reject(**kw):
                if getattr(kw.get('fn'),'jit_function',None) in (kernels._mm,kernels._mv,_reduce_splits,_quantize_a8_rows):
                    raise RuntimeError('Unwarmed W8A8 kernel')
                return old_hook(**kw) if old_hook else False
            JITFunction.cache_hook=reject
        out=super().forward(*args,**kwargs)
        if first:
            assert all(m.impl.calls==1 for m in self._awq_objects.values())
        return out
