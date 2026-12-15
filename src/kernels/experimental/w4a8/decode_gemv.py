"""Experimental M=1 same-recipe W4A8 SIMT GEMV, not a deployed model path.

Preserves original A8 quantization, group128 integer dots, four contiguous
K partitions, sequential group FP32 scaled accumulation, per-partition token
scale, and original sequential four-part reduction. GPU exactness must still
be checked because compiler choices are not established by this source.
"""
import torch
import triton
import triton.language as tl
import navigation_precision_repair_kernels as old


@triton.jit
def _gemv(A, AS, W, Z, S, PARTIAL, K: tl.constexpr, N: tl.constexpr,
          EXPANDED_NK: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    cols = tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, 128)
    groups: tl.constexpr = K // 128
    per_split: tl.constexpr = (groups + SPLIT - 1) // SPLIT
    acc = tl.zeros((BN,), tl.float32)
    for index in range(per_split):
        group = split * per_split + index
        valid_group = group < groups
        k = group * 128 + ks
        a = tl.load(A+k, valid_group, 0).to(tl.int32)
        if EXPANDED_NK:
            b = tl.load(W+cols[:, None]*K+k[None, :], (cols[:, None] < N) & valid_group, 0).to(tl.int32)
        else:
            packed_cols = tile * (BN//8) + tl.arange(0, BN//8)
            packed = tl.load(W+k[None, :]*(N//8)+packed_cols[:, None],
                (packed_cols[:, None] < N//8) & valid_group, 0)
            zeros = tl.load(Z+group*(N//8)+packed_cols, (packed_cols < N//8) & valid_group, 0)
            lane = tl.arange(0, 8)
            shift = (lane//2+(lane%2)*4)*4
            weight = ((packed[:, None, :] >> shift[None, :, None]) & 15).reshape((BN,128))
            zero = ((zeros[:, None] >> shift[None, :]) & 15).reshape((BN,))
            b = weight-zero[:, None]
        # Integer sums cannot overflow: 128*127*15 = 243840 per group.
        partial = tl.sum(a[None, :]*b, axis=1).to(tl.float32)
        scale = tl.load(S+group*N+cols, (cols < N) & valid_group, 0).to(tl.float32)
        acc += partial*scale
    token_scale = tl.load(AS)
    acc *= token_scale
    tl.store(PARTIAL+split*N+cols, acc, cols < N)


def linear_from_quantized(a, activation_scale, qweight, scales, qzeros,
                          expanded_nk=None, bn=32, num_warps=4):
    assert a.ndim == 2 and a.shape[0] == 1 and a.dtype == torch.int8
    k,n = a.shape[1],scales.shape[1]
    assert k % 128 == 0 and n % 64 == 0 and bn in (16,32,64) and num_warps in (4,8)
    assert activation_scale.shape == (1,) and activation_scale.dtype == torch.float32
    assert qweight.shape == (k,n//8) and qzeros.shape == (k//128,n//8)
    if expanded_nk is not None:
        assert expanded_nk.shape == (n,k) and expanded_nk.dtype == torch.int8
    partial = torch.empty((4,1,n),dtype=torch.float32,device=a.device)
    output = torch.empty((1,n),dtype=torch.float16,device=a.device)
    _gemv[(triton.cdiv(n,bn),4)](a,activation_scale,
        qweight if expanded_nk is None else expanded_nk,qzeros,scales,partial,k,n,
        expanded_nk is not None,bn,4,num_warps=num_warps,num_stages=2)
    old._reduce_splits[(triton.cdiv(n,256),)](partial,output,n,4,256)
    return output


def linear(x,qweight,scales,qzeros,expanded_nk=None,bn=32,num_warps=4):
    assert x.ndim == 2 and x.shape[0] == 1
    a,activation_scale = old.quantize_activations(x,8)
    return linear_from_quantized(a,activation_scale,qweight,scales,qzeros,expanded_nk,bn,num_warps)
