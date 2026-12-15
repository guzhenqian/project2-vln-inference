"""Native group128 W4A16 arithmetic for single-row decode and output-blocked packed weights."""
import torch
import triton
import triton.language as tl
from lmdeploy.pytorch.kernels.cuda.awq_kernels import _unpack_weight


def repack(qweight, bn):
    """[K,N/8] -> [N/BN,K,BN/8]. Every int32 packed word is retained."""
    k,pn=qweight.shape
    return qweight.reshape(k, pn//(bn//8), bn//8).permute(1,0,2).contiguous()


@triton.jit
def _one(A,W,S,Z,C,K:tl.constexpr,N:tl.constexpr,BN:tl.constexpr,
         BK:tl.constexpr,SPLIT:tl.constexpr,PIPE:tl.constexpr,BLOCKED:tl.constexpr):
    nblock=tl.program_id(0)
    part=tl.program_id(1)
    n=nblock*BN+tl.arange(0,BN)
    packed_n=tl.arange(0,BN//8)
    kidx=tl.arange(0,BK)
    fake_row=tl.arange(0,16)
    acc=tl.zeros((16,BN),tl.float32)
    for group in tl.range(part,K//128,SPLIT,num_stages=PIPE):
        scale=tl.load(S+group*N+n)[None,:]
        zero=_unpack_weight(tl.load(Z+group*(N//8)+nblock*(BN//8)+packed_n)[None,:])
        for sub in tl.static_range(128//BK):
            k=group*128+sub*BK+kidx
            if BLOCKED:
                words=tl.load(W+nblock*K*(BN//8)+k[:,None]*(BN//8)+packed_n[None,:])
            else:
                words=tl.load(W+k[:,None]*(N//8)+nblock*(BN//8)+packed_n[None,:])
            w=(_unpack_weight(words)-zero)*scale
            x=tl.broadcast_to(tl.load(A+k)[None,:],(16,BK))
            acc=tl.dot(x,w,acc=acc)
    # Store only the actual (single) activation row, in FP16 as the original.
    dest=C+fake_row[:,None]*N+n[None,:]
    if SPLIT>1:
        tl.atomic_add(dest,acc.to(tl.float16),mask=fake_row[:,None]==0,sem='relaxed',scope='gpu')
    else:
        tl.store(dest,acc.to(tl.float16),mask=fake_row[:,None]==0)


def run(x,weight,scales,zeros,bn,bk,warps,stages):
    assert x.shape[0]==1 and x.dtype==torch.float16 and x.is_contiguous()
    k,n=x.shape[1],scales.shape[1]
    split=max(1,k//4096)
    out=x.new_zeros((1,n)) if split>1 else x.new_empty((1,n))
    _one[(n//bn,split)](x,weight,scales,zeros,out,k,n,bn,bk,split,stages,
        weight.ndim==3,num_warps=warps,num_stages=2)
    return out
