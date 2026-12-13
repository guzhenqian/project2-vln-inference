"""Single-row W4A8 with exact independent byte subtraction and group-major weights."""
import torch
import triton
import triton.language as tl

import navigation_precision_repair_kernels as original
from navigation_w4a8_decode_dp4a_20261204 import _dp4a
from navigation_w4a8_opt_kernels_20261130 import PreparedWeight


@triton.jit
def _interleave(W, O, COUNT: tl.constexpr, BLOCK: tl.constexpr, INVERSE: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(W + i, i < COUNT, 0).to(tl.uint32, bitcast=True)
    out = tl.full((BLOCK,), 0, tl.uint32)
    for j in tl.static_range(8):
        old_shift = 4 * j
        new_shift = (j % 4) * 8 + (j // 4) * 4
        if INVERSE:
            out = out | (((word >> new_shift) & 15) << old_shift)
        else:
            out = out | (((word >> old_shift) & 15) << new_shift)
    tl.store(O + i, out.to(tl.int32, bitcast=True), i < COUNT)


def reorder(words, inverse=False):
    assert words.is_cuda and words.is_contiguous() and words.dtype == torch.int32
    out = torch.empty_like(words)
    _interleave[(triton.cdiv(words.numel(), 256),)](words, out, words.numel(), 256, inverse)
    return out


def prepare(grouped, tile_n=0):
    assert grouped.layout == 'group_major'
    words = reorder(grouped.weight)
    assert torch.equal(reorder(words, inverse=True), grouped.weight)
    name = 'group_major_byte_interleaved'
    if tile_n:
        assert tile_n == 16 and grouped.n % tile_n == 0
        g = grouped.k // 128
        words = words.view(g, grouped.n // tile_n, tile_n, 16).transpose(0, 1).contiguous()
        restored = words.transpose(0, 1).contiguous().view_as(grouped.weight)
        assert torch.equal(reorder(restored, inverse=True), grouped.weight)
        name = 'tile16_group_major_byte_interleaved'
    return PreparedWeight(words, grouped.scales, grouped.zeros, grouped.k, grouped.n,
                          name, words.numel() * words.element_size())


@triton.jit
def _gemv(A4, AS, W, Z, S, Y, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr,
          TILED: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    groups: tl.constexpr = K // 128
    per_split: tl.constexpr = (groups + 3) // 4
    slots = tl.arange(0, 16)
    acc = tl.zeros((BN,), tl.float32)
    for index in range(per_split):
        group = split * per_split + index
        valid = group < groups
        if TILED:
            row = (cols // 16 * groups + group) * 16 + cols % 16
        else:
            row = group * N + cols
        word = tl.load(W + row[:, None] * 16 + slots[None, :],
                       (cols[:, None] < N) & valid, 0).to(tl.uint32, bitcast=True)
        zero = tl.load(Z + group * N + cols, (cols < N) & valid, 0).to(tl.uint32)
        zeros4 = zero[:, None] * 0x01010101
        # Add 128 to each unsigned byte before subtraction to stop every
        # cross-byte borrow. Flipping bit 7 restores the signed INT8 lanes.
        lo = ((((word & 0x0f0f0f0f) | 0x80808080) - zeros4) ^ 0x80808080).to(tl.int32, bitcast=True)
        hi = (((((word >> 4) & 0x0f0f0f0f) | 0x80808080) - zeros4) ^ 0x80808080).to(tl.int32, bitcast=True)
        a0 = tl.load(A4 + group * 32 + 2 * slots, valid, 0)
        a1 = tl.load(A4 + group * 32 + 2 * slots + 1, valid, 0)
        products = _dp4a(a0[None, :], lo, tl.zeros((BN, 16), tl.int32))
        products = _dp4a(a1[None, :], hi, products)
        scale = tl.load(S + group * N + cols, (cols < N) & valid, 0).to(tl.float32)
        acc += tl.sum(products, axis=1).to(tl.float32) * scale
    tl.store(Y + split * N + cols, acc * tl.load(AS), cols < N)


def linear(x, prepared, bn=16):
    assert x.is_cuda and x.is_contiguous() and x.shape == (1, prepared.k) and x.dtype == torch.float16
    assert prepared.layout in ('group_major_byte_interleaved', 'tile16_group_major_byte_interleaved')
    k, n = prepared.k, prepared.n
    a, scale = original.quantize_activations(x, 8)
    partial = torch.empty((4, 1, n), dtype=torch.float32, device=x.device)
    out = torch.empty((1, n), dtype=torch.float16, device=x.device)
    _gemv[(triton.cdiv(n, bn), 4)](a.view(torch.int32), scale, prepared.weight, prepared.zeros,
                                   prepared.scales, partial, k, n, bn,
                                   prepared.layout == 'tile16_group_major_byte_interleaved',
                                   num_warps=4, num_stages=2)
    original._reduce_splits[(triton.cdiv(n,256),)](partial, out, n, 4, 256)
    return out
