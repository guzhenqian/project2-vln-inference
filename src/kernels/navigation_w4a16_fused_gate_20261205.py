"""Fuse a W4A16 gate/up projection and its native FP16 rounding and SiLU."""
import torch
import triton
import triton.language as tl
from lmdeploy.pytorch.kernels.cuda.activation import fast_expf
from lmdeploy.pytorch.kernels.cuda.awq_kernels import _unpack_weight


def interleave(t, half_tile):
    rows,cols=t.shape
    assert cols%(2*half_tile)==0
    return t.reshape(rows,2,-1,half_tile).transpose(1,2).contiguous().reshape(rows,cols)


@triton.jit(do_not_specialize=['M'])
def _gate(X,W,S,Z,Y,M,K:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,
          PIPE:tl.constexpr,PACKED:tl.constexpr,INTERLEAVED:tl.constexpr):
    pid=tl.program_id(0)
    nt:tl.constexpr=N//BN
    mt=tl.cdiv(M,BM)
    first=pid//(8*nt)*8
    height=tl.minimum(8,mt-first)
    m=(first+(pid%(8*nt))%height)*BM+tl.arange(0,BM)
    nblock=(pid%(8*nt))//height
    i=tl.arange(0,BN)
    j=tl.arange(0,BN//8)
    if INTERLEAVED:
        n=nblock*BN+i
        wn=nblock*(BN//8)+j
    else:
        n=nblock*(BN//2)+i%(BN//2)+(i//(BN//2))*(N//2)
        wn=nblock*(BN//16)+j%(BN//16)+(j//(BN//16))*(N//16)
    kk=tl.arange(0,128)
    acc=tl.full((BM,BN),0,tl.float32)
    for group in tl.range(0,K//128,num_stages=PIPE):
        k=group*128+kk
        if PACKED:
            w=_unpack_weight(tl.load(W+k[:,None]*(N//8)+wn[None,:]))
            z=_unpack_weight(tl.load(Z+group*(N//8)+wn)[None,:])
            scale=tl.load(S+group*N+n)[None,:]
            weight=(w-z)*scale
        else:
            weight=tl.load(W+k[:,None]*N+n[None,:])
        a=tl.load(X+(m%M)[:,None]*K+k[None,:])
        acc=tl.dot(a,weight,acc=acc)
    # Match the original GEMM store and subsequent activation load precisely.
    rounded=tl.trans(tl.reshape(acc.to(tl.float16),(BM,2,BN//2)),0,2,1)
    gate,up=tl.split(rounded)
    g=gate.to(tl.float32)
    out=(g/(1.+fast_expf(-g)))*up.to(tl.float32)
    ncol=nblock*(BN//2)+tl.arange(0,BN//2)
    tl.store(Y+m[:,None]*(N//2)+ncol[None,:],out,mask=m[:,None]<M)


def run(x,weight,scales,zeros,config,*,interleaved,packed):
    bm,bn,warps,stages=config
    m,k=x.shape
    n=scales.shape[1]
    assert x.dtype==torch.float16 and x.is_contiguous() and k==2560 and n==19456
    assert weight.dtype==(torch.int32 if packed else torch.float16)
    out=x.new_empty((m,n//2))
    _gate[(triton.cdiv(m,bm)*(n//bn),)](x,weight,scales,zeros,out,m,k,n,bm,bn,stages,
            packed,interleaved,num_warps=warps,num_stages=stages)
    return out
