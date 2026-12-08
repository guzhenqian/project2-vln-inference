"""Prefill directly from the compressed weight layout used by the single-token kernel."""
import torch
import triton
import triton.language as tl
from lmdeploy.pytorch.kernels.cuda.awq_kernels import _unpack_weight


@triton.jit(do_not_specialize=['M'])
def _prefill(X, W, Z, S, Y, M, K: tl.constexpr, N: tl.constexpr,
             PN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             SPLIT: tl.constexpr, PIPE: tl.constexpr):
    pid, split = tl.program_id(0), tl.program_id(1)
    mt, nt = tl.cdiv(M, BM), N // BN
    first = pid // (8 * nt) * 8
    mt_group = tl.minimum(8, mt - first)
    m = (first + (pid % (8 * nt)) % mt_group) * BM + tl.arange(0, BM)
    nb = (pid % (8 * nt)) // mt_group
    n = nb * BN + tl.arange(0, BN)
    wn = nb * (BN // 8) + tl.arange(0, BN // 8)
    packed_tile = PN // 8
    base_w = (wn // packed_tile) * (K * packed_tile) + wn % packed_tile
    k_local = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for group in tl.range(split, K // 128, SPLIT, num_stages=PIPE):
        z = _unpack_weight(tl.load(Z + group * (N // 8) + wn)[None, :])
        s = tl.load(S + group * N + n)[None, :]
        for piece in tl.static_range(128 // BK):
            k = group * 128 + piece * BK + k_local
            words = tl.load(W + k[:, None] * packed_tile + base_w[None, :])
            weights = (_unpack_weight(words) - z) * s
            a = tl.load(X + (m[:, None] % M) * K + k[None, :])
            acc = tl.dot(a, weights, acc=acc)
    dest = Y + m[:, None] * N + n[None, :]
    if SPLIT > 1:
        tl.atomic_add(dest, acc.to(tl.float16), mask=m[:, None]<M, sem='relaxed', scope='gpu')
    else:
        tl.store(dest, acc.to(tl.float16), mask=m[:, None]<M)


def linear(x, packed, scales, zeros, config):
    bm, bn, bk, warps, pipe = config
    m, k = x.shape
    blocks, stored_k, packed_columns = packed.shape
    pn = 8 * packed_columns
    n = scales.shape[1]
    assert (1 < m <= 3072 and k == stored_k and n == blocks * pn and n % bn == 0
            and x.dtype == scales.dtype == torch.float16 and x.is_contiguous()
            and packed.dtype == torch.int32 and packed.is_contiguous())
    split = max(1, k // 4096)
    out = x.new_zeros((m,n)) if split > 1 else x.new_empty((m,n))
    grid = (triton.cdiv(m,bm) * (n//bn), split)
    _prefill[grid](x, packed, zeros, scales, out, m, k, n, pn, bm, bn, bk, split, pipe,
                   num_warps=warps, num_stages=pipe)
    return out
