"""Same-recipe W4A8 prefill candidates, isolated from the historical runtime.

The activation quantizer is the original per-token maxabs/RN quantizer. Weight
scales remain per K128 group; no weight requantization or scale approximation
is introduced. ``expanded_*`` exactly stores (uint4 - uint4_zero) as INT8 and
costs K*N additional resident bytes. ``repacked_nk`` keeps uint4 storage but
packs along K, with an exact unpacked INT8 zero table. Original checkpoint
tensors are never modified. Decode routing is the caller's responsibility.

There is no implicit tuning, persistent global tensor cache, or import-time
CUDA work. Callers must select and warm a configuration before measurement.
Split-K changes floating-point summation order and needs numerical acceptance;
the default split=1 retains sequential group accumulation.
"""
from dataclasses import dataclass
import hashlib

import torch
import triton
import triton.language as tl

import navigation_precision_repair_kernels as original


LAYOUTS = ('packed', 'expanded_kn', 'expanded_nk', 'repacked_nk')
DEFAULT_CONFIG = dict(bm=64, bn=128, split_k=1, num_warps=4, num_stages=2,
                      group_m=8)
_FROZEN = False
_FROZEN_CACHE = None
_PREVIOUS_CACHE_HOOK = None


@triton.jit
def _expand_exact(W, Z, Q, K: tl.constexpr, N: tl.constexpr,
                  NK: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Enumerate in destination physical order to keep stores coalesced.
    if NK:
        n, k = offset // K, offset % K
    else:
        k, n = offset // N, offset % N
    valid = offset < K * N
    lane = n % 8
    shift = (lane // 2 + (lane % 2) * 4) * 4
    word = tl.load(W + k * (N // 8) + n // 8, valid, 0)
    zero = tl.load(Z + (k // 128) * (N // 8) + n // 8, valid, 0)
    value = ((word >> shift) & 15) - ((zero >> shift) & 15)
    tl.store(Q + offset, value.to(tl.int8), valid)


@triton.jit
def _repack_nk(W, Q, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n, k_word = offset // (K // 8), offset % (K // 8)
    valid = n < N
    lane = n % 8
    shift = (lane // 2 + (lane % 2) * 4) * 4
    slots = tl.arange(0, 8)
    k = k_word[:, None] * 8 + slots[None, :]
    word = tl.load(W + k * (N // 8) + n[:, None] // 8, valid[:, None], 0)
    value = (word >> shift[:, None]) & 15
    packed = tl.sum(value << (slots[None, :] * 4), 1)
    tl.store(Q + offset, packed.to(tl.int32), valid)


@triton.jit
def _unpack_zeros(Z, O, N: tl.constexpr, GROUPS: tl.constexpr,
                  BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group, n = offset // N, offset % N
    lane = n % 8
    shift = (lane // 2 + (lane % 2) * 4) * 4
    z = tl.load(Z + group * (N // 8) + n // 8, group < GROUPS, 0)
    tl.store(O + offset, ((z >> shift) & 15).to(tl.int8), group < GROUPS)


@triton.jit(do_not_specialize=['M'])
def _linear_layout(A, AS, W, Z, S, Y, M, K: tl.constexpr, N: tl.constexpr,
                   LAYOUT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   SPLIT_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid, split = tl.program_id(0), tl.program_id(1)
    m_tiles, n_tiles = tl.cdiv(M, BM), tl.cdiv(N, BN)
    tile_group = pid // (GROUP_M * n_tiles)
    first_m = tile_group * GROUP_M
    group_m = tl.minimum(m_tiles - first_m, GROUP_M)
    within_group = pid % (GROUP_M * n_tiles)
    row_tile = first_m + within_group % group_m
    column_tile = within_group // group_m
    rows = row_tile * BM + tl.arange(0, BM)
    cols = column_tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, 128)
    groups: tl.constexpr = K // 128
    groups_per_split: tl.constexpr = (groups + SPLIT_K - 1) // SPLIT_K
    acc = tl.zeros((BM, BN), tl.float32)
    for index in range(groups_per_split):
        group = split * groups_per_split + index
        valid_group = group < groups
        k = group * 128 + ks
        a = tl.load(A + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & valid_group, 0)
        if LAYOUT == 1:  # Expanded centered INT8 [K,N].
            b = tl.load(W + k[:, None] * N + cols[None, :],
                        valid_group & (cols[None, :] < N), 0)
        elif LAYOUT == 2:  # Expanded centered INT8 physical [N,K].
            b = tl.load(W + cols[None, :] * K + k[:, None],
                        valid_group & (cols[None, :] < N), 0)
        else:  # Packed uint4 physical [N,K/8], natural consecutive-K order.
            words = group * 16 + tl.arange(0, 16)
            packed = tl.load(W + cols[:, None] * (K // 8) + words[None, :],
                             (cols[:, None] < N) & valid_group, 0)
            shifts = tl.arange(0, 8) * 4
            raw = ((packed[:, :, None] >> shifts[None, None, :]) & 15).reshape((BN, 128))
            zero = tl.load(Z + group * N + cols, (cols < N) & valid_group, 0)
            b = (raw - zero[:, None]).to(tl.int8).trans()
        weight_scale = tl.load(S + group * N + cols, valid_group & (cols < N), 0)
        partial = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
        acc += partial * weight_scale[None, :].to(tl.float32)
    row_scale = tl.load(AS + rows, rows < M, 0)
    acc *= row_scale[:, None]
    if SPLIT_K == 1:
        tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.float16),
                 (rows[:, None] < M) & (cols[None, :] < N))
    else:
        tl.store(Y + split * M * N + rows[:, None] * N + cols[None, :], acc,
                 (rows[:, None] < M) & (cols[None, :] < N))


@dataclass
class PreparedWeight:
    weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    k: int
    n: int
    layout: str
    additional_resident_bytes: int

    def receipt(self):
        return dict(layout=self.layout, k=self.k, n=self.n,
                    arithmetic='original_group128_weight_scales_original_per_token_A8',
                    weight_shape=list(self.weight.shape), weight_stride=list(self.weight.stride()),
                    weight_dtype=str(self.weight.dtype), zeros_dtype=str(self.zeros.dtype),
                    additional_resident_bytes=self.additional_resident_bytes,
                    original_checkpoint_unchanged=True, weight_requantization=False)


def _validate_weight(qweight, scales, qzeros):
    if qweight.ndim != 2 or scales.ndim != 2 or qzeros.ndim != 2:
        raise ValueError('Expected two-dimensional packed weight, scales and zeros')
    k, n = qweight.shape[0], scales.shape[1]
    if (k <= 0 or k % 128 or n <= 0 or n % 64 or
            qweight.shape != (k, n // 8) or qzeros.shape != (k // 128, n // 8) or
            scales.shape != (k // 128, n) or qweight.dtype != torch.int32 or
            qzeros.dtype != torch.int32 or scales.dtype != torch.float16):
        raise ValueError('Expected original asymmetric W4 group128 tensor contract')
    if any(not t.is_cuda or not t.is_contiguous() or t.device != qweight.device
           or t.data_ptr() % 16 for t in (qweight, scales, qzeros)):
        raise ValueError('Expected aligned contiguous tensors on one CUDA device')
    return k, n


def prepare_weight(qweight, scales, qzeros, layout='packed'):
    """Explicit startup-only lossless conversion; no GPU synchronization here.

    The caller must retain original tensors for its native decode path and
    measure startup time/peak memory separately. Conversion is on the current
    stream; consumption must respect normal stream ordering.
    """
    if _FROZEN:
        raise RuntimeError('Weight preparation is startup-only and frozen')
    if layout not in LAYOUTS:
        raise ValueError('Unknown weight layout: ' + str(layout))
    k, n = _validate_weight(qweight, scales, qzeros)
    if layout == 'packed':
        return PreparedWeight(qweight, scales, qzeros, k, n, layout, 0)
    if layout in ('expanded_kn', 'expanded_nk'):
        shape = (k, n) if layout == 'expanded_kn' else (n, k)
        weight = torch.empty(shape, dtype=torch.int8, device=qweight.device)
        _expand_exact[(triton.cdiv(k * n, 1024),)](
            qweight, qzeros, weight, k, n, layout == 'expanded_nk', 1024, num_warps=4)
        return PreparedWeight(weight, scales, qzeros, k, n, layout, k * n)
    weight = torch.empty((n, k // 8), dtype=torch.int32, device=qweight.device)
    zeros = torch.empty((k // 128, n), dtype=torch.int8, device=qweight.device)
    _repack_nk[(triton.cdiv(n * (k // 8), 128),)](qweight, weight, k, n, 128, num_warps=4)
    _unpack_zeros[(triton.cdiv((k // 128) * n, 1024),)](qzeros, zeros, n, k // 128, 1024, num_warps=4)
    return PreparedWeight(weight, scales, zeros, k, n, layout, k * n // 2 + k // 128 * n)


def quantize_activations(x):
    """Use the original quantizer's exact kernel, including scale floor/RN."""
    if (x.ndim != 2 or x.dtype != torch.float16 or not x.is_cuda or
            not x.is_contiguous() or x.data_ptr() % 16 or
            not 1 <= x.shape[0] <= original.MAX_ROWS or x.shape[1] % 128):
        raise ValueError('Expected aligned contiguous CUDA FP16 [M,K], 1<=M<=3072')
    m, k = x.shape
    quantized = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scales = torch.empty((m,), device=x.device, dtype=torch.float32)
    original._quantize_a8_rows[(m,)](x, quantized, scales, k, triton.next_power_of_2(k))
    return quantized, scales


def validated_config(config=None):
    result = dict(DEFAULT_CONFIG)
    if config is not None:
        if set(config) - set(result):
            raise ValueError('Unknown launch configuration fields')
        result.update(config)
    if (result['bm'] not in (16, 32, 64, 128) or result['bn'] not in (32, 64, 128, 256) or
            result['split_k'] not in (1, 2, 4, 8) or result['num_warps'] not in (4, 8) or
            result['num_stages'] not in (1, 2, 3, 4) or result['group_m'] not in (1, 4, 8, 16)):
        raise ValueError('Unsupported launch choice')
    return result


def linear_from_quantized(a, activation_scales, prepared, config=None):
    """Measured GEMM-only entry. Includes layout loads, group scales and split sum."""
    cfg = validated_config(config)
    m, k = a.shape
    n = prepared.n
    if (a.ndim != 2 or a.dtype != torch.int8 or k != prepared.k or not a.is_contiguous() or
            not 1 <= m <= original.MAX_ROWS or activation_scales.shape != (m,) or
            activation_scales.dtype != torch.float32 or not activation_scales.is_contiguous() or
            a.device != prepared.weight.device or activation_scales.device != a.device or
            any(t.data_ptr() % 16 for t in (a, activation_scales))):
        raise ValueError('Invalid prequantized input contract')
    out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    split = cfg['split_k']
    target = torch.empty((split, m, n), device=a.device, dtype=torch.float32) if split > 1 else out
    grid = (triton.cdiv(m, cfg['bm']) * triton.cdiv(n, cfg['bn']), split)
    if prepared.layout == 'packed':
        # The exact original body exposes tile/warp/stage/split choices; GROUP_M
        # is fixed at eight in that historical body and cannot be overridden.
        if cfg['group_m'] != 8:
            raise ValueError('Original packed kernel uses group_m=8')
        original._linear_repair[grid](
            a, activation_scales, prepared.weight, prepared.zeros, prepared.scales,
            target, m, k, n, 4, 8, cfg['bm'], cfg['bn'], split,
            num_warps=cfg['num_warps'], num_stages=cfg['num_stages'])
    else:
        layout_id = {'expanded_kn': 1, 'expanded_nk': 2, 'repacked_nk': 3}[prepared.layout]
        _linear_layout[grid](
            a, activation_scales, prepared.weight, prepared.zeros, prepared.scales,
            target, m, k, n, layout_id, cfg['bm'], cfg['bn'], split, cfg['group_m'],
            num_warps=cfg['num_warps'], num_stages=cfg['num_stages'])
    if split > 1:
        original._reduce_splits[(triton.cdiv(m * n, 256),)](target, out, m * n, split, 256)
    return out


def linear(x, prepared, config=None):
    """End-to-end A8 quantization + same-recipe projection, fresh FP16 output."""
    if x.ndim != 2 or x.shape[1] != prepared.k or x.device != prepared.weight.device:
        raise ValueError('Input and prepared weight geometry/device mismatch')
    a, activation_scales = quantize_activations(x)
    return linear_from_quantized(a, activation_scales, prepared, config)


def candidate_configs(quick=True):
    """Finite offline screen; callers freeze winners before model execution."""
    choices = ([(64, 64, 4, 2), (64, 128, 4, 2), (128, 64, 4, 2)] if quick else [
        (32, 64, 4, 2), (64, 64, 4, 2), (64, 128, 4, 2),
        (128, 64, 4, 2), (128, 64, 8, 2), (64, 128, 8, 2),
        (128, 128, 8, 1), (128, 128, 8, 2), (64, 256, 8, 1),
        (128, 64, 4, 3), (64, 128, 4, 3),
    ])
    return [dict(bm=bm, bn=bn, split_k=split, num_warps=warps,
                 num_stages=stages, group_m=8)
            for bm, bn, warps, stages in choices for split in (1, 2)]


def jit_objects():
    """JIT inventory, including the original arithmetic functions we reuse."""
    return (_expand_exact, _repack_nk, _unpack_zeros, _linear_layout,
            original._quantize_a8_rows, original._linear_repair, original._reduce_splits)


def cache_snapshot():
    result = {}
    for kernel in jit_objects():
        keys = []
        for device, entries in kernel.cache.items():
            for key in entries:
                keys.append(hashlib.sha256((str(device) + ':' + str(key)).encode()).hexdigest())
        result[kernel.__name__] = dict(count=len(keys), key_sha256=sorted(keys))
    return result


def _reject_cold_compile(**kwargs):
    jit = getattr(kwargs.get('fn'), 'jit_function', None)
    if _FROZEN and any(jit is kernel for kernel in jit_objects()):
        raise RuntimeError('Frozen W4A8 optimization rejected a cold kernel launch: '
                           + str(getattr(kwargs.get('fn'), 'name', '?')))
    if _PREVIOUS_CACHE_HOOK is not None:
        return _PREVIOUS_CACHE_HOOK(**kwargs)
    return False


def freeze():
    """Freeze after all selected weights, prefill shapes and decode are warmed.

    Shares original JITs deliberately: the caller must warm its unchanged
    decode path before this guard is installed. Freeze does not warm, tune,
    synchronize or assert numerical acceptance on the caller's behalf.
    """
    global _FROZEN, _FROZEN_CACHE, _PREVIOUS_CACHE_HOOK
    if _FROZEN:
        if cache_snapshot() != _FROZEN_CACHE:
            raise RuntimeError('Compiled kernel cache changed after freeze')
        return snapshot()
    from triton.runtime.jit import JITFunction
    _PREVIOUS_CACHE_HOOK = JITFunction.cache_hook
    JITFunction.cache_hook = _reject_cold_compile
    _FROZEN_CACHE = cache_snapshot()
    _FROZEN = True
    return snapshot()


def snapshot():
    cache = cache_snapshot()
    return dict(frozen=_FROZEN, cache=cache,
                cache_unchanged_since_freeze=(cache == _FROZEN_CACHE) if _FROZEN else None,
                runtime_tuning=False, weight_requantization=False)
