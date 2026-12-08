"""Prefill with packed W4 unpacked once into signed bytes; activations stay FP16."""
import torch
import triton
import triton.language as tl

from navigation_w4a8_opt_kernels_20261130 import prepare_weight


@triton.jit(do_not_specialize=['M'])
def _centered(X, Q, S, Y, M, K: tl.constexpr, N: tl.constexpr,
              NK: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.program_id(1)
    mt, nt = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = (pid // (8 * nt)) * 8
    count = tl.minimum(mt - first, 8)
    rem = pid % (8 * nt)
    m = (first + rem % count) * BM + tl.arange(0, BM)
    n = rem // count * BN + tl.arange(0, BN)
    offset_k = tl.arange(0, 128)
    total = tl.full((BM, BN), 0, tl.float32)
    for group in range(lane, K // 128, SPLIT):
        k = group * 128 + offset_k
        x = tl.load(X + (m[:, None] % M) * K + k[None, :])
        if NK:
            q = tl.trans(tl.load(Q + n[:, None] * K + k[None, :]))
        else:
            q = tl.load(Q + k[:, None] * N + n[None, :])
        scale = tl.load(S + group * N + n)
        w = q.to(tl.float16) * scale[None, :]
        total = tl.dot(x, w, acc=total)
    dst = Y + m[:, None] * N + n[None, :]
    if SPLIT > 1:
        tl.atomic_add(dst, total.to(tl.float16), mask=m[:, None] < M, sem='relaxed', scope='gpu')
    else:
        tl.store(dst, total.to(tl.float16), mask=m[:, None] < M)


def prepare(qweight, scales, qzeros, layout):
    if layout not in ('expanded_kn', 'expanded_nk'):
        raise ValueError(f'Unsupported weight cache layout {layout}')
    return prepare_weight(qweight, scales, qzeros, layout)


def linear(x, weight, bm, bn, warps, stages):
    m, k = x.shape
    n = weight.n
    if not (x.dtype == torch.float16 and x.is_contiguous() and x.device == weight.weight.device
            and k == weight.k and n % bn == 0 and 1 < m <= 3072):
        raise ValueError('Expected contiguous multi-row FP16 input aligned with the W4 cache')
    split = max(1, k // 4096)
    y = x.new_zeros((m, n)) if split > 1 else x.new_empty((m, n))
    grid = (triton.cdiv(m, bm) * (n // bn), split)
    _centered[grid](x, weight.weight, weight.scales, y, m, k, n,
                    weight.layout == 'expanded_nk', bm, bn, split,
                    num_warps=warps, num_stages=stages)
    return y
