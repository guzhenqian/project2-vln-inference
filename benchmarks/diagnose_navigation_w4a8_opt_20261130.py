"""Independent numerical checks and Nsight Compute capture for W4A8 candidates.

Uses the frozen selection and actual checkpoint. It does not write any model,
historical run, kernel or selection. CPU INT64/FP64 reference calculation is
independent of the Triton linear implementation. This is not navigation-quality
validation. CUDA work runs only under main(), and GPU ownership is serialized.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import re
import traceback


ROOT = Path(__file__).resolve().parents[1]
FUSED = {'qkv': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
         'o': ['self_attn.o_proj'], 'gate_up': ['mlp.gate_proj', 'mlp.up_proj'],
         'down': ['mlp.down_proj']}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def unpack_original_cpu(tensor, torch):
    assert tensor.device.type == 'cpu' and tensor.dtype == torch.int32
    # This explicit lane order follows the checkpoint format, independently of
    # the candidate's device bit-twiddling and layout transformation kernels.
    return torch.stack([(tensor >> shift) & 15
                        for shift in (0, 16, 4, 20, 8, 24, 12, 28)], -1).reshape(tensor.shape[0], -1)


def verify_weight(prepared, qw_cpu, ws_cpu, qz_cpu, torch, n_chunk=256):
    k, n = prepared.k, prepared.n
    assert torch.equal(prepared.scales.cpu(), ws_cpu), 'Original group scales changed'
    if prepared.layout == 'packed':
        assert torch.equal(prepared.weight.cpu(), qw_cpu)
        assert torch.equal(prepared.zeros.cpu(), qz_cpu)
        return dict(layout=prepared.layout, exact=True, logical_elements=k * n,
                    additional_resident_bytes=prepared.additional_resident_bytes)
    for start in range(0, n, n_chunk):
        end = min(start + n_chunk, n)
        raw = unpack_original_cpu(qw_cpu[:, start // 8:end // 8], torch)
        zeros = unpack_original_cpu(qz_cpu[:, start // 8:end // 8], torch)
        centered = raw - zeros.repeat_interleave(128, 0)
        if prepared.layout == 'expanded_kn':
            actual = prepared.weight[:, start:end].cpu().to(torch.int32)
            assert torch.equal(actual, centered), ('expanded_kn', start)
        elif prepared.layout == 'expanded_nk':
            actual = prepared.weight[start:end, :].cpu().T.to(torch.int32)
            assert torch.equal(actual, centered), ('expanded_nk', start)
        elif prepared.layout == 'repacked_nk':
            words = prepared.weight[start:end, :].cpu()
            actual_raw = torch.stack([(words >> shift) & 15 for shift in range(0, 32, 4)], -1)
            actual_raw = actual_raw.reshape(end - start, k).T
            actual_zeros = prepared.zeros[:, start:end].cpu().to(torch.int32)
            assert torch.equal(actual_raw, raw), ('repacked_nk_weight', start)
            assert torch.equal(actual_zeros, zeros), ('repacked_nk_zero', start)
        else:
            raise ValueError(prepared.layout)
    return dict(layout=prepared.layout, exact=True, logical_elements=k * n,
                additional_resident_bytes=prepared.additional_resident_bytes)


def activation_reference_cpu(x, actual_q, actual_scale, torch):
    """Independent CPU float32 maxabs/multiply/divide/ties-to-even pipeline."""
    x_cpu = x.cpu().to(torch.float32)
    scales = (x_cpu.abs().amax(dim=1) * (1.0 / 127)).clamp_min(1.e-8)
    quantized = (x_cpu / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
    q_cpu, s_cpu = actual_q.cpu(), actual_scale.cpu()
    q_equal, s_equal = torch.equal(q_cpu, quantized), torch.equal(s_cpu, scales)
    if not q_equal or not s_equal:
        raise AssertionError(dict(activation_integer_exact=q_equal,
                                  activation_scale_exact=s_equal,
                                  mismatch_count=int((q_cpu != quantized).sum()),
                                  scale_max_error=float((s_cpu - scales).abs().max())))
    return quantized, scales, dict(integer_bytes_exact=True, scales_exact=True,
                                  elements=quantized.numel(), rows=x.shape[0])


def sampled_cpu_reference(a_cpu, a_scale_cpu, qw_cpu, ws_cpu, qz_cpu, torch):
    m, k = a_cpu.shape
    n = ws_cpu.shape[1]
    rows = sorted(set((0, min(1, m - 1), m // 2, m - 1)))
    cols = sorted(set((0, 1, 7, 8, 15, 16, 63, 64, n // 2, n // 2 + 1, n - 8, n - 1)))
    shifts = torch.tensor([(c % 8 // 2 + c % 2 * 4) * 4 for c in cols], dtype=torch.int64)
    packed_cols = torch.tensor([c // 8 for c in cols], dtype=torch.int64)
    integer_weights = ((qw_cpu[:, packed_cols].to(torch.int64) >> shifts[None, :]) & 15)
    integer_zeros = ((qz_cpu[:, packed_cols].to(torch.int64) >> shifts[None, :]) & 15)
    centered = integer_weights - integer_zeros.repeat_interleave(128, 0)
    selected_a = a_cpu[rows].to(torch.int64)
    scales = ws_cpu[:, cols].to(torch.float64)
    result = torch.zeros((len(rows), len(cols)), dtype=torch.float64)
    for group in range(k // 128):
        begin, end = group * 128, (group + 1) * 128
        # Exact integer product and sum; conversion happens after each K128.
        partial = selected_a[:, begin:end] @ centered[begin:end, :]
        result += partial.to(torch.float64) * scales[group][None, :]
    result *= a_scale_cpu[rows].to(torch.float64)[:, None]
    return result, rows, cols


def output_metrics(output, reference, rows, cols, torch, tolerance):
    if not bool(torch.isfinite(output).all()):
        raise AssertionError('Non-finite candidate/baseline output')
    actual = output[rows][:, cols].cpu().to(torch.float64)
    delta = actual - reference
    relative = float(delta.norm() / reference.norm().clamp_min(1.e-30))
    if relative > tolerance:
        raise AssertionError(('Independent CPU INT64/FP64 error', relative, tolerance))
    return dict(relative_l2=relative, max_abs=float(delta.abs().max()),
                finite_all=True, sampled_rows=rows, sampled_columns=cols,
                reference='CPU INT64 group128 dot; FP64 group/token scaling',
                tolerance=tolerance)


def compiled_evidence(arm, a, asc, qw, scales, qz, prepared, config, old, new, torch):
    """Get the handle of the actual matrix kernel launch outside profiling."""
    import triton
    m, k = a.shape
    n = scales.shape[1]
    cfg = old.launch_config(m, k) if arm == 'old' else new.validated_config(config)
    split = cfg['split_k']
    target = torch.empty((split, m, n) if split > 1 else (m, n), device=a.device,
                         dtype=torch.float32 if split > 1 else torch.float16)
    grid = (triton.cdiv(m, cfg['bm']) * triton.cdiv(n, cfg['bn']), split)
    if arm == 'old' or prepared.layout == 'packed':
        handle = old._linear_repair[grid](
            a, asc, qw, qz, scales, target, m, k, n, 4, 8,
            cfg['bm'], cfg['bn'], split,
            num_warps=cfg['num_warps'], num_stages=cfg['num_stages'])
    else:
        layout_id = {'expanded_kn': 1, 'expanded_nk': 2, 'repacked_nk': 3}[prepared.layout]
        handle = new._linear_layout[grid](
            a, asc, prepared.weight, prepared.zeros, prepared.scales, target,
            m, k, n, layout_id, cfg['bm'], cfg['bn'], split, cfg['group_m'],
            num_warps=cfg['num_warps'], num_stages=cfg['num_stages'])
    torch.cuda.synchronize()
    ptx = handle.asm.get('ptx', '')
    if '.s8.s8.' not in ptx:
        raise AssertionError('Actual matrix kernel lacks expected INT8 MMA PTX')
    metadata = getattr(handle, 'metadata', None)
    meta = metadata._asdict() if hasattr(metadata, '_asdict') else vars(metadata) if hasattr(metadata, '__dict__') else {}
    scalar_meta = {key: value for key, value in meta.items()
                   if isinstance(value, (str, int, float, bool)) or value is None}
    return dict(config=cfg, ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                n_regs=getattr(handle, 'n_regs', None), n_spills=getattr(handle, 'n_spills', None),
                shared_bytes=getattr(metadata, 'shared', None), metadata=scalar_meta,
                mma_opcodes=sorted(set(re.findall(r'mma\.sync[^\s]+', ptx))),
                scope='Actual compiled kernel resources; not measured utilization or occupancy')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--algorithm', choices=['awq', 'gptq'])
    p.add_argument('--layers', nargs='+', type=int, default=[0, 18, 35])
    p.add_argument('--projection', nargs='+', choices=list(FUSED), default=list(FUSED))
    p.add_argument('--m', type=int, default=2815)
    p.add_argument('--rows', nargs='+', type=int)
    p.add_argument('--patterns', nargs='+', choices=['random', 'zero', 'tiny', 'outlier'],
                   default=['random', 'zero', 'tiny', 'outlier'])
    p.add_argument('--layouts', nargs='+', choices=['packed', 'expanded_kn', 'expanded_nk', 'repacked_nk'],
                   default=['packed', 'expanded_kn', 'expanded_nk', 'repacked_nk'])
    p.add_argument('--tolerance', type=float, default=0.001)
    p.add_argument('--profile-only', action='store_true')
    p.add_argument('--arm', choices=['old', 'candidate'], default='candidate')
    p.add_argument('--profile-component', choices=['full', 'gemm', 'quant'], default='full')
    p.add_argument('--profile-repeats', type=int, default=1)
    args = p.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'logs') or out.exists():
        raise ValueError('Output must be a new directory inside project logs')
    if args.profile_repeats < 1 or any(layer not in range(36) for layer in args.layers):
        raise ValueError('Invalid repetitions/layers')
    out.mkdir(parents=True)
    lock_handles = []
    for lock_path in (ROOT / 'logs/navigation_latency_study_20261120.lock', Path('/tmp/navigation_repair_gpu.lock')):
        handle = lock_path.open('a+')
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_handles.append(handle)
    import torch
    from safetensors import safe_open
    import navigation_precision_repair_kernels as old
    import navigation_w4a8_opt_kernels_20261130 as new
    torch.backends.cuda.matmul.allow_tf32 = False
    selection = json.loads(args.selection.read_text())
    algorithm = args.algorithm or selection['algorithm']
    if algorithm != selection['algorithm']:
        raise ValueError('Algorithm differs from frozen selection')
    kernel_path = ROOT / 'checks/navigation_w4a8_opt_kernels_20261130.py'
    if sha(kernel_path) != selection['kernel_sha256']:
        raise ValueError('Candidate kernel changed since selection')
    spec = json.loads((ROOT / 'setup/navigation-precision-20261110.json').read_text())['groups'][algorithm + '_w4a8']
    model = ROOT / spec['model'] / 'model.safetensors'
    weights_sha = sha(model)
    if weights_sha != selection['model_weights_sha256']:
        raise ValueError('Actual checkpoint SHA differs from selection')
    result = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                  algorithm=algorithm, actual_checkpoint_independently_read=True,
                  model_weights_sha256=weights_sha, kernel_sha256=sha(kernel_path),
                  selection_sha256=sha(args.selection), script_sha256=sha(Path(__file__)),
                  profile_only=args.profile_only, gpu=torch.cuda.get_device_name(),
                  layouts=[], numerical=[], kernel_resources=[])
    write(out / 'result.json', result)

    def load(reader, layer, projection):
        prefixes = [f'model.language_model.layers.{layer}.{part}' for part in FUSED[projection]]
        return [torch.cat([reader.get_tensor(prefix + '.' + suffix) for prefix in prefixes], dim=1).contiguous()
                for suffix in ('qweight', 'scales', 'qzeros')]

    def chosen(k, n, m):
        choices = [row for row in selection['shapes'] if row['k'] == k and row['n'] == n]
        if not choices:
            raise ValueError('No selected configuration for geometry')
        # Exact measured M wins. Unmeasured boundary probes use nearest frozen
        # M; no timing or online configuration selection is performed here.
        row = min(choices, key=lambda item: abs(item['m'] - m))
        cfg = dict(row['config'])
        return cfg.pop('representation'), cfg, row['m']

    try:
        with safe_open(str(model), framework='pt', device='cpu') as reader, torch.inference_mode():
            for layer in (args.layers[:1] if args.profile_only else args.layers):
                for projection in (args.projection[:1] if args.profile_only else args.projection):
                    qw_cpu, ws_cpu, qz_cpu = load(reader, layer, projection)
                    qw, ws, qz = (value.cuda() for value in (qw_cpu, ws_cpu, qz_cpu))
                    k, n = qw.shape[0], ws.shape[1]
                    if not args.profile_only:
                        for layout in args.layouts:
                            trial = new.prepare_weight(qw, ws, qz, layout)
                            check = verify_weight(trial, qw_cpu, ws_cpu, qz_cpu, torch)
                            check.update(layer=layer, projection=projection)
                            result['layouts'].append(check)
                            del trial
                        write(out / 'result.json', result)
                    for m in ([args.m] if args.profile_only else args.rows or [args.m]):
                        layout, cfg, selected_m = chosen(k, n, m)
                        prepared = new.prepare_weight(qw, ws, qz, layout)
                        patterns = ['random'] if args.profile_only else args.patterns
                        for pattern in patterns:
                            torch.manual_seed(20261130 + layer * 100 + m)
                            x = torch.randn((m, k), dtype=torch.float16, device='cuda')
                            if pattern == 'zero':
                                x.zero_()
                            elif pattern == 'tiny':
                                x.mul_(2.0 ** -20)
                            elif pattern == 'outlier':
                                x.clamp_(-4, 4).mul_(16)
                                x[0, 0] = 1024
                                x[-1, -1] = -1024
                            a, asc = new.quantize_activations(x)
                            if args.profile_only:
                                if args.profile_component == 'quant':
                                    fn = lambda: new.quantize_activations(x)
                                elif args.profile_component == 'gemm':
                                    fn = (lambda: old.linear_from_quantized(a, asc, qw, ws, qz, m, k, 4, 8)
                                          if args.arm == 'old' else new.linear_from_quantized(a, asc, prepared, cfg))
                                else:
                                    fn = (lambda: old.precision_linear(x, qw, ws, qz, 4, 8)
                                          if args.arm == 'old' else new.linear(x, prepared, cfg))
                                for _ in range(5):
                                    output = fn()
                                torch.cuda.synchronize()
                                resources = compiled_evidence(args.arm, a, asc, qw, ws, qz,
                                                              prepared, cfg, old, new, torch)
                                result['kernel_resources'].append(dict(layer=layer, projection=projection,
                                                                       m=m, arm=args.arm, **resources))
                                torch.cuda.profiler.start()
                                try:
                                    torch.cuda.nvtx.range_push('w4a8_' + args.arm + '_' + args.profile_component)
                                    for _ in range(args.profile_repeats):
                                        output = fn()
                                    torch.cuda.synchronize()
                                    torch.cuda.nvtx.range_pop()
                                finally:
                                    torch.cuda.profiler.stop()
                                result['profile'] = dict(arm=args.arm, component=args.profile_component,
                                                        repetitions=args.profile_repeats,
                                                        projection=projection, layer=layer, m=m, k=k, n=n,
                                                        representation=layout, selected_m=selected_m,
                                                        config=cfg, finite=bool(torch.isfinite(output[0] if isinstance(output, tuple) else output).all()),
                                                        profiler_region_completed=True)
                                del output
                            else:
                                q_cpu, scales_cpu, activation = activation_reference_cpu(x, a, asc, torch)
                                reference, rows, cols = sampled_cpu_reference(q_cpu, scales_cpu, qw_cpu,
                                                                             ws_cpu, qz_cpu, torch)
                                old_output = old.precision_linear(x, qw, ws, qz, 4, 8)
                                new_output = new.linear_from_quantized(a, asc, prepared, cfg)
                                old_metrics = output_metrics(old_output, reference, rows, cols, torch, args.tolerance)
                                new_metrics = output_metrics(new_output, reference, rows, cols, torch, args.tolerance)
                                if pattern == 'zero' and (bool(old_output.any()) or bool(new_output.any())):
                                    raise AssertionError('Zero input did not produce zero projection output')
                                delta = new_output.float() - old_output.float()
                                pair_relative = float(delta.norm() / old_output.float().norm().clamp_min(1.e-30))
                                if pair_relative > args.tolerance:
                                    raise AssertionError(('Full candidate vs old error', pair_relative))
                                row = dict(layer=layer, projection=projection, m=m, k=k, n=n, pattern=pattern,
                                           representation=layout, selected_m=selected_m, config=cfg,
                                           activation=activation, old=old_metrics, candidate=new_metrics,
                                           full_candidate_vs_old_relative_l2=pair_relative,
                                           full_candidate_vs_old_exact=torch.equal(new_output, old_output))
                                result['numerical'].append(row)
                                if pattern == 'random':
                                    for arm in ('old', 'candidate'):
                                        resources = compiled_evidence(arm, a, asc, qw, ws, qz,
                                                                      prepared, cfg, old, new, torch)
                                        result['kernel_resources'].append(dict(layer=layer, projection=projection,
                                                                               m=m, arm=arm, **resources))
                                print(json.dumps(dict(layer=layer, projection=projection, m=m, pattern=pattern,
                                                      candidate_ref_l2=new_metrics['relative_l2'],
                                                      candidate_old_l2=pair_relative)), flush=True)
                                del q_cpu, scales_cpu, reference, old_output, new_output, delta
                            del x, a, asc
                            write(out / 'result.json', result)
                        del prepared
                    del qw_cpu, ws_cpu, qz_cpu, qw, ws, qz
                    gc.collect()
                    torch.cuda.empty_cache()
            result.update(status='complete', finished_utc=datetime.now(timezone.utc).isoformat(),
                          numerical_scope='Synthetic FP16 activations only; no navigation-quality or fullmodel-speed claim',
                          references='Whole activation bytes/scales on CPU; whole weight layouts checked in chunks; sampled output CPU INT64/FP64')
            write(out / 'result.json', result)
    except BaseException as exc:
        result.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        write(out / 'result.json', result)
        raise


if __name__ == '__main__':
    main()
