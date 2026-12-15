"""M1 packed NK dp4a, four original split sums inside one CTA.

This removes the partial tensor and final reduction kernel. Explicit rounded
FP32 multiply/add preserve the inter-kernel rounding boundaries of the old
split implementation. Loss of split-grid parallelism may cost more than saved
launches; this is an experiment, not a selected service route.
"""
import torch
import triton
import triton.language as tl
import navigation_precision_repair_kernels as old
from navigation_w4a8_decode_dp4a_20261204 import _center_four_nibbles,_dp4a


@triton.jit
def _gemv_seqsplit(A4,AS,W,Z,S,Y,K:tl.constexpr,N:tl.constexpr,BN:tl.constexpr):
    cols=tl.program_id(0)*BN+tl.arange(0,BN)
    slots=tl.arange(0,16)
    groups:tl.constexpr=K//128
    per_split:tl.constexpr=(groups+3)//4
    total=tl.zeros((BN,),tl.float32)
    token_scale=tl.load(AS)
    for split in tl.static_range(4):
        acc=tl.zeros((BN,),tl.float32)
        for index in range(per_split):
            group=split*per_split+index
            valid=group<groups
            word=tl.load(W+cols[:,None]*(K//8)+group*16+slots[None,:],(cols[:,None]<N)&valid,0)
            zero=tl.load(Z+group*N+cols,(cols<N)&valid,0).to(tl.int32)
            lo=_center_four_nibbles(word,zero[:,None])
            hi=_center_four_nibbles(word>>16,zero[:,None])
            a0=tl.load(A4+group*32+2*slots,valid,0)
            a1=tl.load(A4+group*32+2*slots+1,valid,0)
            products=_dp4a(a0[None,:],lo,tl.zeros((BN,16),tl.int32))
            products=_dp4a(a1[None,:],hi,products)
            partial=tl.sum(products,axis=1).to(tl.float32)
            scale=tl.load(S+group*N+cols,(cols<N)&valid,0).to(tl.float32)
            acc+=partial*scale
        # Prevent the compiler from contracting token scale with final sum:
        # the original implementation first materializes FP32 partials.
        scaled=tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;',
            constraints='=f,f,f',args=[acc,token_scale],dtype=tl.float32,is_pure=True,pack=1)
        total=tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;',
            constraints='=f,f,f',args=[total,scaled],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(Y+cols,total.to(tl.float16),cols<N)


def linear(x,prepared,num_warps=4):
    assert x.shape==(1,prepared.k) and prepared.layout=='repacked_nk'
    assert num_warps in (4,8)
    a,activation_scale=old.quantize_activations(x,8)
    output=torch.empty((1,prepared.n),dtype=torch.float16,device=x.device)
    _gemv_seqsplit[(triton.cdiv(prepared.n,16),)](a.view(torch.int32),activation_scale,
        prepared.weight,prepared.zeros,prepared.scales,output,prepared.k,prepared.n,16,
        num_warps=num_warps,num_stages=2)
    return output
