"""M1 dp4a layout-only probe: packed W4 [K/128, N, 16 words].

Arithmetic matches the frozen packed-NK dp4a path. Startup preparation only
permutes whole int32 words; scales, zeros, split4 and A8 rules are unchanged.
This module does not install the layout into any running model.
"""
import torch
import triton
import triton.language as tl
import navigation_precision_repair_kernels as old
from navigation_w4a8_decode_dp4a_20261204 import _center_four_nibbles, _dp4a
from navigation_w4a8_opt_kernels_20261130 import PreparedWeight


def prepare_groupmajor(repacked):
    """Allocate a standalone microbenchmark layout; share scales and zeros."""
    assert repacked.layout == 'repacked_nk'
    k, n = repacked.k, repacked.n
    assert k % 128 == 0 and repacked.weight.shape == (n, k // 8)
    weight = repacked.weight.view(n, k // 128, 16).permute(1, 0, 2).contiguous()
    return PreparedWeight(weight, repacked.scales, repacked.zeros, k, n,
                          'group_major', weight.numel() * weight.element_size())


@triton.jit
def _gemv_groupmajor(A4, AS, W, Z, S, Y, K: tl.constexpr, N: tl.constexpr,
                    BN: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    cols = tile * BN + tl.arange(0, BN)
    groups: tl.constexpr = K // 128
    per_split: tl.constexpr = (groups + 3) // 4
    slots = tl.arange(0, 16)
    acc = tl.zeros((BN,), tl.float32)
    for index in range(per_split):
        group = split * per_split + index
        valid = group < groups
        word = tl.load(W + (group * N + cols[:, None]) * 16 + slots[None, :],
                       (cols[:, None] < N) & valid, 0)
        zero = tl.load(Z + group * N + cols, (cols < N) & valid, 0).to(tl.int32)
        lo = _center_four_nibbles(word, zero[:, None])
        hi = _center_four_nibbles(word >> 16, zero[:, None])
        a0 = tl.load(A4 + group * 32 + 2 * slots, valid, 0)
        a1 = tl.load(A4 + group * 32 + 2 * slots + 1, valid, 0)
        products = _dp4a(a0[None, :], lo, tl.zeros((BN, 16), tl.int32))
        products = _dp4a(a1[None, :], hi, products)
        partial = tl.sum(products, axis=1).to(tl.float32)
        scale = tl.load(S + group * N + cols, (cols < N) & valid, 0).to(tl.float32)
        acc += partial * scale
    acc *= tl.load(AS)
    tl.store(Y + split * N + cols, acc, cols < N)


def linear(x, prepared, bn=16):
    assert x.shape == (1, prepared.k) and x.dtype == torch.float16 and x.is_cuda
    assert prepared.layout == 'group_major' and bn in (16, 32)
    k, n = prepared.k, prepared.n
    assert prepared.weight.shape == (k // 128, n, 16)
    assert prepared.weight.is_contiguous() and prepared.weight.dtype == torch.int32
    a, activation_scale = old.quantize_activations(x, 8)
    partial = torch.empty((4, 1, n), dtype=torch.float32, device=x.device)
    output = torch.empty((1, n), dtype=torch.float16, device=x.device)
    _gemv_groupmajor[(triton.cdiv(n, bn), 4)](
        a.view(torch.int32), activation_scale, prepared.weight, prepared.zeros,
        prepared.scales, partial, k, n, bn, num_warps=4, num_stages=2)
    old._reduce_splits[(triton.cdiv(n, 256),)](partial, output, n, 4, 256)
    return output
