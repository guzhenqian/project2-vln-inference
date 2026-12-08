"""Experimental M1 dp4a paths for exact repacked W4 NK or centered INT8 NK.

The four K partitions, FP32 group accumulation and final reduction match the
old balanced W4A8 source. This does not install or replace any model weights.
"""
import torch
import triton
import triton.language as tl
import navigation_precision_repair_kernels as old


@triton.jit
def _center_four_nibbles(word, zero):
    b0 = ((word & 15)-zero) & 255
    b1 = (((word >> 4) & 15)-zero) & 255
    b2 = (((word >> 8) & 15)-zero) & 255
    b3 = (((word >> 12) & 15)-zero) & 255
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@triton.jit
def _dp4a(a,b,c):
    return tl.inline_asm_elementwise('dp4a.s32.s32 $0, $1, $2, $3;',
        constraints='=r,r,r,r',args=[a,b,c],dtype=tl.int32,is_pure=True,pack=1)


@triton.jit
def _gemv_dp4a(A4,AS,W,Z,S,Y,K:tl.constexpr,N:tl.constexpr,
               PACKED_W4:tl.constexpr,BN:tl.constexpr):
    tile,split = tl.program_id(0),tl.program_id(1)
    cols = tile*BN+tl.arange(0,BN)
    groups:tl.constexpr = K//128
    per_split:tl.constexpr = (groups+3)//4
    WORDS:tl.constexpr = 16 if PACKED_W4 else 32
    slots = tl.arange(0,WORDS)
    acc = tl.zeros((BN,),tl.float32)
    for index in range(per_split):
        group = split*per_split+index
        valid = group < groups
        if PACKED_W4:
            word = tl.load(W+cols[:,None]*(K//8)+group*16+slots[None,:],(cols[:,None]<N)&valid,0)
            zero = tl.load(Z+group*N+cols,(cols<N)&valid,0).to(tl.int32)
            lo = _center_four_nibbles(word,zero[:,None])
            hi = _center_four_nibbles(word >> 16,zero[:,None])
            a0 = tl.load(A4+group*32+2*slots,valid,0)
            a1 = tl.load(A4+group*32+2*slots+1,valid,0)
            products = _dp4a(a0[None,:],lo,tl.zeros((BN,WORDS),tl.int32))
            products = _dp4a(a1[None,:],hi,products)
        else:
            word = tl.load(W+cols[:,None]*(K//4)+group*32+slots[None,:],(cols[:,None]<N)&valid,0)
            a0 = tl.load(A4+group*32+slots,valid,0)
            products = _dp4a(a0[None,:],word,tl.zeros((BN,WORDS),tl.int32))
        partial = tl.sum(products,axis=1).to(tl.float32)
        scale = tl.load(S+group*N+cols,(cols<N)&valid,0).to(tl.float32)
        acc += partial*scale
    acc *= tl.load(AS)
    tl.store(Y+split*N+cols,acc,cols<N)


def linear(x,prepared,bn=16):
    assert x.shape == (1,prepared.k) and x.dtype == torch.float16 and x.is_cuda
    assert prepared.layout in ('repacked_nk','expanded_nk') and bn in (16,32)
    a,activation_scale = old.quantize_activations(x,8)
    k,n=prepared.k,prepared.n
    packed=prepared.layout=='repacked_nk'
    weight=prepared.weight if packed else prepared.weight.view(torch.int32)
    partial=torch.empty((4,1,n),dtype=torch.float32,device=x.device)
    output=torch.empty((1,n),dtype=torch.float16,device=x.device)
    _gemv_dp4a[(triton.cdiv(n,bn),4)](a.view(torch.int32),activation_scale,weight,
        prepared.zeros,prepared.scales,partial,k,n,packed,bn,num_warps=4,num_stages=2)
    old._reduce_splits[(triton.cdiv(n,256),)](partial,output,n,4,256)
    return output
