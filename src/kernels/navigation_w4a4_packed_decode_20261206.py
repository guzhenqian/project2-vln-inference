"""W4A4 single-token dot product reusing the exact same packed tiles as INT4 Prefill."""
import torch
import triton
import triton.language as tl

import navigation_precision_repair_kernels as original
from navigation_w4a4_fast_20261206 import quantize
from navigation_w4a8_decode_dp4a_20261204 import _center_four_nibbles, _dp4a


@triton.jit
def _packed_decode(A,AS,W,Z,S,Y,K:tl.constexpr,N:tl.constexpr,BN:tl.constexpr,GROUPSUM:tl.constexpr):
    cols=tl.program_id(0)*BN+tl.arange(0,BN)
    split=tl.program_id(1)
    groups:tl.constexpr=K//128
    span:tl.constexpr=(groups+3)//4
    slot=tl.arange(0,16)
    acc=tl.zeros((BN,),tl.float32)
    for i in range(span):
        g=split*span+i
        offset=((g*4+slot[None,:]//4)*N+cols[:,None])*4+slot[None,:]%4
        word=tl.load(W+offset,(cols[:,None]<N)&(g<groups),0)
        zero=tl.load(Z+g*N+cols,(cols<N)&(g<groups),0).to(tl.int32)
        a0=tl.load(A+g*32+slot*2,g<groups,0)
        a1=tl.load(A+g*32+slot*2+1,g<groups,0)
        if GROUPSUM:
            lo=_center_four_nibbles(word,0)
            hi=_center_four_nibbles(word>>16,0)
        else:
            lo=_center_four_nibbles(word,zero[:,None])
            hi=_center_four_nibbles(word>>16,zero[:,None])
        p=_dp4a(a0[None,:],lo,tl.zeros((BN,16),tl.int32))
        p=_dp4a(a1[None,:],hi,p)
        integer=tl.sum(p,axis=1)
        if GROUPSUM:
            ones=tl.full((16,),0x01010101,tl.int32)
            sub=_dp4a(a0,ones,tl.zeros((16,),tl.int32))
            sub=_dp4a(a1,ones,sub)
            integer -= zero*tl.sum(sub,axis=0)
        ws=tl.load(S+g*N+cols,(cols<N)&(g<groups),0).to(tl.float32)
        xs=tl.load(AS+g,g<groups,0)
        acc+=integer.to(tl.float32)*ws*xs
    tl.store(Y+split*N+cols,acc,cols<N)


def linear(x,weight,config):
    _,bn,warps,groupsum=config
    assert weight.layout=='packed_mma' and x.shape==(1,weight.k) and x.is_cuda and x.dtype==torch.float16
    a,scale=quantize(x)
    n=weight.n
    partial=torch.empty((4,1,n),dtype=torch.float32,device=x.device)
    out=torch.empty((1,n),dtype=torch.float16,device=x.device)
    _packed_decode[(triton.cdiv(n,bn),4)](a.view(torch.int32),scale,weight.weight,weight.zeros,weight.scales,
                    partial,weight.k,n,bn,groupsum,num_warps=warps,num_stages=2)
    original._reduce_splits[(triton.cdiv(n,256),)](partial,out,n,4,256)
    return out


def configurations():
    return [(-2,bn,4,flag) for bn in (8,16,32,64) for flag in (0,1)]
