"""Single-row W4A8 experiment reusing repacked NK weights verbatim."""
import torch
import triton
import triton.language as tl

import navigation_precision_repair_kernels as original
from navigation_w4a8_decode_dp4a_20261204 import _dp4a


@triton.jit
def _quantize_group_sums(X, Q, SCALE, SUMS, K: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    x = tl.load(X + col, col < K, 0).to(tl.float32)
    # Keep the exact per-token rule, floor and round-to-nearest from the frozen quantizer.
    scale = tl.maximum(tl.max(tl.abs(x), 0) * (1.0 / 127), 1.e-8)
    rounded = tl.inline_asm_elementwise('cvt.rni.s32.f32 $0, $1;', '=r,f', [tl.div_rn(x, scale)],
                                        dtype=tl.int32, is_pure=True, pack=1)
    q = tl.minimum(tl.maximum(rounded, -127), 127)
    # One packed weight word holds w0..w7. The low nibbles of its four bytes
    # contain w0,w2,w4,w6. Store the activation bytes in that same order.
    destination = col // 8 * 8 + (col % 2) * 4 + col % 8 // 2
    tl.store(Q + destination, q.to(tl.int8), col < K)
    tl.store(SCALE, scale)
    group = tl.arange(0, BLOCK // 128)
    tl.store(SUMS + group, tl.sum(tl.reshape(q, (BLOCK // 128, 128)), 1), group < K // 128)


@triton.jit
def _group_gemv(A, AS, SUMS, W, Z, S, Y, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    groups: tl.constexpr = K // 128
    per_split: tl.constexpr = (groups + 3) // 4
    slots = tl.arange(0, 16)
    acc = tl.zeros((BN,), tl.float32)
    for index in range(per_split):
        group = split * per_split + index
        valid = group < groups
        words = tl.load(W + cols[:, None] * (K // 8) + group * 16 + slots[None, :],
                        (cols[:, None] < N) & valid, 0)
        even = words & 0x0f0f0f0f
        odd = (words >> 4) & 0x0f0f0f0f
        a_even = tl.load(A + group * 32 + 2 * slots, valid, 0)
        a_odd = tl.load(A + group * 32 + 2 * slots + 1, valid, 0)
        products = _dp4a(a_even[None, :], even, tl.zeros((BN, 16), tl.int32))
        products = _dp4a(a_odd[None, :], odd, products)
        zero = tl.load(Z + group * N + cols, (cols < N) & valid, 0).to(tl.int32)
        a_sum = tl.load(SUMS + group, valid, 0)
        centered = tl.sum(products, axis=1) - a_sum * zero
        scale = tl.load(S + group * N + cols, (cols < N) & valid, 0).to(tl.float32)
        acc += centered.to(tl.float32) * scale
    tl.store(Y + split * N + cols, acc * tl.load(AS), cols < N)


def linear(x, prepared, bn=16):
    k, n = prepared.k, prepared.n
    assert prepared.layout == 'repacked_nk' and x.shape == (1, k) and x.is_contiguous()
    assert x.device == prepared.weight.device and x.is_cuda and x.dtype == torch.float16
    a = torch.empty((1, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((1,), device=x.device, dtype=torch.float32)
    sums = torch.empty((k // 128,), device=x.device, dtype=torch.int32)
    _quantize_group_sums[(1,)](x, a, scale, sums, k, triton.next_power_of_2(k))
    partial = torch.empty((4, 1, n), dtype=torch.float32, device=x.device)
    output = torch.empty((1, n), dtype=torch.float16, device=x.device)
    _group_gemv[(triton.cdiv(n, bn), 4)](a.view(torch.int32), scale, sums, prepared.weight,
                                          prepared.zeros, prepared.scales, partial, k, n, bn,
                                          num_warps=4, num_stages=2)
    original._reduce_splits[(triton.cdiv(n, 256),)](partial, output, n, 4, 256)
    return output
