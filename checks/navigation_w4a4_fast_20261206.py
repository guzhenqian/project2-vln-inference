"""Exact group-128 A4 with expanded-byte or packed integer execution."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

import navigation_precision_repair_kernels as original
from navigation_w4a8_opt_kernels_20261130 import PreparedWeight, prepare_weight as layout_weight


SOURCE=Path(__file__).with_name('navigation_w4a4_mma_20261206.cu')
LIB=SOURCE.parents[1]/'logs/navigation_w4a4_pilot_20261206/native_build/packed_sm89.cubin'


@lru_cache(maxsize=1)
def native_kernel():
    if torch.cuda.get_device_capability()!=(8,9):
        raise ValueError('The native INT4 executable is compiled for SM89')
    pointer,uint=ctypes.c_void_p,ctypes.c_uint
    driver=ctypes.CDLL('libcuda.so.1')
    driver.cuModuleLoad.argtypes=[ctypes.POINTER(pointer),ctypes.c_char_p]
    driver.cuModuleGetFunction.argtypes=[ctypes.POINTER(pointer),pointer,ctypes.c_char_p]
    driver.cuLaunchKernel.argtypes=[pointer,uint,uint,uint,uint,uint,uint,uint,pointer,ctypes.POINTER(pointer),ctypes.POINTER(pointer)]
    module=pointer()
    assert driver.cuModuleLoad(ctypes.byref(module),str(LIB).encode())==0
    functions=[]
    for i in range(4):
        handle=pointer()
        assert driver.cuModuleGetFunction(ctypes.byref(handle),module,f'w4a4_mma_{i}'.encode())==0
        functions.append(handle)
    def run(tensors,m,n,groups,i):
        rm,cn=((1,2),(1,4),(2,4),(2,8))[i]
        values=[pointer(t.data_ptr()) for t in tensors]+[ctypes.c_int(v) for v in (m,n,groups)]
        params=(pointer*len(values))(*(ctypes.addressof(v) for v in values))
        return driver.cuLaunchKernel(functions[i],triton.cdiv(n,cn*16),triton.cdiv(m,rm*32),1,128,1,1,0,
                                     torch.cuda.current_stream().cuda_stream,params,None)
    return run


def prepare_weight(qw,scale,z,layout):
    if layout=='expanded_nk':
        return layout_weight(qw,scale,z,layout)
    if layout!='packed_mma':
        raise ValueError(layout)
    prepared=layout_weight(qw,scale,z,'repacked_nk')
    k,n=prepared.k,prepared.n
    packed=prepared.weight.reshape(n,k//128,4,4).permute(1,2,0,3).contiguous()
    return PreparedWeight(packed,scale,prepared.zeros,k,n,layout,prepared.additional_resident_bytes)


@triton.jit
def _activation_bytes(X, A, S, K: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    groups = tl.program_id(1) * TILE + tl.arange(0, TILE)
    ks = groups[:, None] * 128 + tl.arange(0, 128)[None, :]
    valid = groups < K // 128
    x = tl.load(X + row * K + ks, valid[:, None], 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1) * (1.0 / 7), 1.e-8)
    q = tl.inline_asm_elementwise(
        'cvt.rni.s32.f32 $0, $1;', constraints='=r,f',
        args=[tl.div_rn(x, scale[:, None])], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(A + row * K + ks, tl.minimum(tl.maximum(q, -7), 7).to(tl.int8), valid[:, None])
    tl.store(S + row * (K // 128) + groups, scale, valid)


@triton.jit
def _activation_packed(X,A,S,SUM,K:tl.constexpr,TILE:tl.constexpr):
    row=tl.program_id(0)
    groups=tl.program_id(1)*TILE+tl.arange(0,TILE)
    valid=groups<K//128
    ks=groups[:,None]*128+tl.arange(0,128)[None,:]
    x=tl.load(X+row*K+ks,valid[:,None],0).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(x),axis=1)*(1.0/7),1.e-8)
    rounded=tl.inline_asm_elementwise('cvt.rni.s32.f32 $0, $1;',constraints='=r,f',
                    args=[tl.div_rn(x,scale[:,None])],dtype=tl.int32,is_pure=True,pack=1)
    q=tl.minimum(tl.maximum(rounded,-7),7)
    words=tl.sum((q&15).reshape((TILE,16,8))<<(tl.arange(0,8)[None,None,:]*4),2)
    tl.store(A+row*(K//8)+groups[:,None]*16+tl.arange(0,16)[None,:],words,valid[:,None])
    tl.store(S+row*(K//128)+groups,scale,valid)
    tl.store(SUM+row*(K//128)+groups,tl.sum(q,1),valid)


@triton.jit(do_not_specialize=['M'])
def _projection(A, AS, W, S, Y, M, K: tl.constexpr, N: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    pid, split = tl.program_id(0), tl.program_id(1)
    mt, nt = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = pid // (8 * nt) * 8
    height = tl.minimum(mt - first, 8)
    index = pid % (8 * nt)
    rows = (first + index % height) * BM + tl.arange(0, BM)
    cols = index // height * BN + tl.arange(0, BN)
    groups: tl.constexpr = K // 128
    span: tl.constexpr = (groups + SPLIT - 1) // SPLIT
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(span):
        group = split * span + i
        ks = group * 128 + tl.arange(0, 128)
        a = tl.load(A + rows[:, None] * K + ks[None, :], (rows[:, None] < M) & (group < groups), 0)
        b = tl.load(W + cols[None, :] * K + ks[:, None], (cols[None, :] < N) & (group < groups), 0)
        ws = tl.load(S + group * N + cols, (cols < N) & (group < groups), 0).to(tl.float32)
        xs = tl.load(AS + rows * groups + group, (rows < M) & (group < groups), 0)
        dot = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
        acc += dot * ws[None, :] * xs[:, None]
    tl.store(Y + (split * M + rows[:, None]) * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _single_token(A, AS, W, S, Y, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    groups: tl.constexpr = K // 128
    span: tl.constexpr = (groups + 3) // 4
    slots = tl.arange(0, 32)
    acc = tl.zeros((BN,), tl.float32)
    for i in range(span):
        group = split * span + i
        word = group * 32 + slots
        a = tl.load(A + word, group < groups, 0)
        b = tl.load(W + cols[:, None] * (K // 4) + word[None, :], (cols[:, None] < N) & (group < groups), 0)
        products = tl.inline_asm_elementwise('dp4a.s32.s32 $0, $1, $2, 0;', constraints='=r,r,r',
                    args=[a[None, :], b], dtype=tl.int32, is_pure=True, pack=1)
        dot = tl.sum(products, axis=1).to(tl.float32)
        ws = tl.load(S + group * N + cols, (cols < N) & (group < groups), 0).to(tl.float32)
        xs = tl.load(AS + group, group < groups, 0)
        acc += dot * ws * xs
    tl.store(Y + split * N + cols, acc, cols < N)


def quantize(x):
    m, k = x.shape
    a = torch.empty((m, k), dtype=torch.int8, device=x.device)
    scales = torch.empty((m, k // 128), dtype=torch.float32, device=x.device)
    _activation_bytes[(m, triton.cdiv(k // 128, 8))](x, a, scales, k, 8, num_warps=4)
    return a, scales


def quantize_packed(x):
    m,k=x.shape
    a=torch.empty((m,k//8),dtype=torch.int32,device=x.device)
    scales=torch.empty((m,k//128),dtype=torch.float32,device=x.device)
    sums=torch.empty_like(scales,dtype=torch.int32)
    _activation_packed[(m,triton.cdiv(k//128,8))](x,a,scales,sums,k,8,num_warps=4)
    return a,scales,sums


def linear(x, weight, config):
    m, k = x.shape
    n = weight.n
    if (not x.is_cuda or not x.is_contiguous()
            or x.dtype != torch.float16 or k != weight.k or not 1 <= m <= 3072):
        raise ValueError('Expected contiguous FP16 [M,K] and prepared weights')
    if config[0]==-1:
        assert weight.layout=='packed_mma' and m>16
        a,xs,sums=quantize_packed(x)
        out=torch.empty((m,n),dtype=torch.float16,device=x.device)
        tensors=(a,xs,sums,weight.weight,weight.zeros,weight.scales,out)
        code=native_kernel()(tensors,m,n,k//128,config[1])
        if code:
            raise RuntimeError(f'Native INT4 projection returned CUDA error {code}')
        return out
    assert weight.layout=='expanded_nk'
    a, xs = quantize(x)
    out = torch.empty((m,n), dtype=torch.float16, device=x.device)
    split = 4 if m <= 16 else 1
    target = torch.empty((split,m,n), dtype=torch.float32, device=x.device) if split > 1 else out
    bm, bn, warps, stages = config
    if bm == 0:
        assert m == 1
        _single_token[(triton.cdiv(n,bn),split)](a.view(torch.int32), xs, weight.weight.view(torch.int32),
                    weight.scales, target, k, n, bn, num_warps=warps, num_stages=stages)
    else:
        grid = (triton.cdiv(m,bm)*triton.cdiv(n,bn),split)
        _projection[grid](a,xs,weight.weight,weight.scales,target,m,k,n,bm,bn,split,
                          num_warps=warps,num_stages=stages)
    if split > 1:
        original._reduce_splits[(triton.cdiv(m*n,256),)](target,out,m*n,split,256)
    return out


def representative(rows):
    if not 1 <= rows <= 3072:
        raise ValueError('Input rows exceed the registered full-Prefill range')
    if rows == 1:
        return 1
    if rows <= 16:
        return 16
    return 17 if rows <= 64 else 701 if rows <= 1758 else 2815


def configurations(rows):
    if rows == 1:
        return [(0,16,4,2), (0,32,4,2), (0,64,4,2), (16,64,4,2)]
    native=[(-1,i,4,1) for i in range(4)] if rows>16 else []
    if rows <= 64:
        return [(16,64,4,2), (32,64,4,2), (32,128,4,2)]+native
    return [(64,64,4,2), (64,128,4,2), (128,64,4,2), (64,128,8,2),
            (128,128,8,1), (128,128,8,2), (32,128,4,2)]+native


def cache_keys():
    return {kernel.__name__: sorted(str(key) for entries in kernel.cache.values() for key in entries)
            for kernel in (_activation_bytes,_activation_packed,_projection,_single_token)}
