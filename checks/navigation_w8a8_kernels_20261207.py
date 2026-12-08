"""Asymmetric byte weights and symmetric per-token A8; group-wise exact integer products."""
import torch
import triton
import triton.language as tl
from navigation_precision_repair_kernels import quantize_activations, _reduce_splits
from navigation_w4a8_decode_dp4a_20261204 import _dp4a


@triton.jit(do_not_specialize=['M'])
def _mm(A,AS,W,Z,S,Y,M,K:tl.constexpr,N:tl.constexpr,T:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,SP:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.program_id(1)*BN+tl.arange(0,BN)
    split=tl.program_id(2)
    per:tl.constexpr=tl.cdiv(K//128,SP)
    acc=tl.full((BM,BN),0,tl.float32)
    for j in range(per):
        g=split*per+j
        k=g*128+tl.arange(0,128)
        a=tl.load(A+rows[:,None]*K+k[None,:],(rows[:,None]<M)&(k[None,:]<K),0)
        if T:
            w=tl.trans(tl.load(W+cols[:,None]*K+k[None,:],(k[None,:]<K)&(cols[:,None]<N),0))
        else:
            raw=tl.load(W+k[:,None]*N+cols[None,:],(k[:,None]<K)&(cols[None,:]<N),0)
            w=(raw.to(tl.int32)-128).to(tl.int8)
        z=tl.load(Z+g*N+cols,(g<K//128)&(cols<N),0).to(tl.int32)
        scale=tl.load(S+g*N+cols,(g<K//128)&(cols<N),0).to(tl.float32)
        integer=tl.dot(a,w,out_dtype=tl.int32)+tl.sum(a.to(tl.int32),1)[:,None]*(128-z[None,:])
        acc=tl.fma(integer.to(tl.float32),scale[None,:],acc)
    act=tl.load(AS+rows,rows<M,0)
    tl.store(Y+(split*M+rows[:,None])*N+cols[None,:],acc*act[:,None],(rows[:,None]<M)&(cols[None,:]<N))


@triton.jit
def _mv(A,AS,W,Z,S,Y,K:tl.constexpr,N:tl.constexpr,BN:tl.constexpr):
    cols=tl.program_id(0)*BN+tl.arange(0,BN)
    split=tl.program_id(1)
    per:tl.constexpr=tl.cdiv(K//128,4)
    v=tl.arange(0,32)
    acc=tl.full((BN,),0,tl.float32)
    for j in range(per):
        g=split*per+j
        a=tl.load(A+g*32+v,g<K//128,0)
        w=tl.load(W+cols[:,None]*(K//4)+g*32+v[None,:],(g<K//128)&(cols[:,None]<N),0)
        dots=tl.sum(_dp4a(w,a[None,:],tl.full((BN,32),0,tl.int32)),1)
        sa=tl.sum(_dp4a(a,tl.full((32,),0x01010101,tl.int32),tl.full((32,),0,tl.int32)),0)
        z=tl.load(Z+g*N+cols,(g<K//128)&(cols<N),0).to(tl.int32)
        scale=tl.load(S+g*N+cols,(g<K//128)&(cols<N),0).to(tl.float32)
        acc=tl.fma((dots+sa*(128-z)).to(tl.float32),scale,acc)
    tl.store(Y+split*N+cols,acc*tl.load(AS),cols<N)


def layout(qw):
    return qw.view(torch.uint8).bitwise_xor(128).T.contiguous().view(torch.int8)


def linear(x,w,z,s,mode):
    m,k=x.shape
    n=s.shape[1]
    assert k%128==0 and n%64==0 and x.dtype==s.dtype==torch.float16
    a,ascale=quantize_activations(x,8)
    out=x.new_empty((m,n))
    sp=4 if m<=16 else 1
    temp=x.new_empty((sp,m,n),dtype=torch.float32) if sp>1 else out
    if mode!='base' and m==1:
        bn=32 if mode=='wide' else 16
        _mv[(triton.cdiv(n,bn),sp)](a.view(torch.int32),ascale,w.view(torch.int32),z,s,temp,k,n,bn)
    else:
        bm=16 if m<=16 else 32 if m<=64 else 64
        bn=256 if mode=='wide' and m>64 else 128 if m>64 else 64
        _mm[(triton.cdiv(m,bm),triton.cdiv(n,bn),sp)](a,ascale,w,z,s,temp,m,k,n,mode!='base',bm,bn,sp,
                                                       num_warps=8 if bn==256 else 4,num_stages=2)
    if sp>1:
        _reduce_splits[(triton.cdiv(m*n,256),)](temp,out,m*n,sp,256)
    return out
