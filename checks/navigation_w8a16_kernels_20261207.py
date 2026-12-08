"""W8A16 kernels for checkpoints with unsigned bytes, K128 scales and zero points."""
import torch
import triton
import triton.language as tl
from navigation_precision_repair_kernels import _reduce_splits


@triton.jit
def _unpack(W,Z,S,D,K:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    valid=i<K*N
    j=(i//N//128)*N+i%N
    w=tl.load(W+i,valid,0).to(tl.int32)
    z=tl.load(Z+j,valid,0).to(tl.int32)
    s=tl.load(S+j,valid,0)
    tl.store(D+i,(w-z).to(tl.float16)*s,valid)


@triton.jit(do_not_specialize=['M'])
def _dense(A,B,Y,M,K:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    mt,nt=tl.cdiv(M,BM),tl.cdiv(N,BN)
    first=(pid//(8*nt))*8
    group=tl.minimum(mt-first,8)
    m=(first+pid%(8*nt)%group)*BM+tl.arange(0,BM)
    n=(pid%(8*nt)//group)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for step in range(K//BK):
        off=k+step*BK
        x=tl.load(A+m[:,None]*K+off[None,:],m[:,None]<M,0)
        w=tl.load(B+off[:,None]*N+n[None,:],n[None,:]<N,0)
        acc=tl.dot(x,w,acc)
    tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


@triton.jit
def _gemv(X,W,Z,S,Y,K:tl.constexpr,N:tl.constexpr,BN:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    split=tl.program_id(1)
    span:tl.constexpr=tl.cdiv(K//128,4)
    k=tl.arange(0,128)
    acc=tl.full((BN,),0,tl.float32)
    for step in range(span):
        g=split*span+step
        off=g*128+k
        valid=g<K//128
        x=tl.load(X+off,valid,0)
        w=tl.load(W+off[:,None]*N+n[None,:],valid&(n[None,:]<N),0).to(tl.int32)
        z=tl.load(Z+g*N+n,valid&(n<N),0).to(tl.int32)
        s=tl.load(S+g*N+n,valid&(n<N),0)
        deq=((w-z[None,:]).to(tl.float16)*s[None,:]).to(tl.float16)
        acc+=tl.sum(x[:,None].to(tl.float32)*deq.to(tl.float32),0)
    tl.store(Y+split*N+n,acc,n<N)


def weight(qw,qz,scales,scratch):
    k,n=qw.shape[0],scales.shape[1]
    w=qw.view(torch.uint8)
    z=qz.view(torch.uint8)
    assert w.shape==(k,n) and z.shape==scales.shape==(k//128,n)
    dense=scratch[:k*n].view(k,n)
    _unpack[(triton.cdiv(k*n,512),)](w,z,scales,dense,k,n,512)
    return dense


def prefill(x,qw,qz,s,scratch,backend):
    b=weight(qw,qz,s,scratch)
    if backend=='blas':
        return torch.mm(x,b)
    assert backend=='tiled'
    m,k=x.shape
    n=b.shape[1]
    y=x.new_empty((m,n))
    bm=32 if m<=64 else 64
    _dense[(triton.cdiv(m,bm)*triton.cdiv(n,128),)](x,b,y,m,k,n,bm,128,32,num_warps=4,num_stages=3)
    return y


def decode(x,qw,qz,s):
    k,n=qw.shape[0],s.shape[1]
    parts=x.new_empty((4,n),dtype=torch.float32)
    out=x.new_empty((1,n))
    _gemv[(triton.cdiv(n,32),4)](x,qw.view(torch.uint8),qz.view(torch.uint8),s,parts,k,n,32)
    _reduce_splits[(triton.cdiv(n,256),)](parts,out,n,4,256)
    return out
