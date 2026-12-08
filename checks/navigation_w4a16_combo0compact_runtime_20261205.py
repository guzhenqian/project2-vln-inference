"""Keep all original W4 Prefill projections; write long-Prefill SiLU output directly in down-projection layout."""
from navigation_stage2_common import ROOT, digest, read


SELECTION = 'logs/navigation_w4a16_latency_20261205/combo0compact_gate_selection_v1.json'
MARLIN_BYTES = 1888727040
CHECK_ROWS = (2810, 2815)


def install():
    import navigation_w4a16_repair_kernels as repair
    native_install = repair.install_for_model

    def install_model(model):
        baseline = native_install(model)
        bind(model, baseline)
        return baseline

    repair.install_for_model = install_model


def bind(model, baseline):
    import torch
    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
    import navigation_w4a16_marlin_runtime_20261205 as marlin
    import navigation_w4a16_repair_kernels as repair

    launch = read(model._fix_dir / 'launch.json')
    selection = read(ROOT / SELECTION)
    assert launch['extra_sources_sha256'][SELECTION] == digest(ROOT / SELECTION)
    assert selection['layers'] == [] and selection['native_compact_layers'] == list(range(36))
    assert selection['fixed_gate_cache_mib'] == 0 and selection['activation'] == 'native_silu_and_mul_contiguous'
    assert selection['shape'] == [2560, 19456] and selection['qualified_rows'] == [1759, 3072]
    budget = selection['memory_budget']
    assert budget['marlin_bytes'] == MARLIN_BYTES
    free, card = torch.cuda.mem_get_info()
    if free < MARLIN_BYTES + (budget['hot_mib'] + budget['reserve_mib']) * 2**20:
        raise MemoryError('Insufficient space for the selected Marlin weights and visual/transient reserve')

    low, high = selection['qualified_rows']
    width, gate_width = selection['shape']
    activ_width = gate_width // 2
    counts = [0] * 36
    rng = torch.Generator(device='cuda').manual_seed(7)
    checks = []
    with torch.inference_mode():
        for i in selection['native_compact_layers']:
            mlp = model.language_model.layers[i].mlp
            proj = mlp.gate_up_proj
            qw, scales, zeros = proj.qweight, proj.scales, proj.qzeros
            assert (qw.shape[0], scales.shape[1]) == (width, gate_width) and proj.bias is None
            previous = mlp.act_fn.forward
            for m in CHECK_ROWS:
                x = torch.randn((m, width), device=qw.device, dtype=torch.float16, generator=rng) * .1
                projected = repair.precision_linear(x, qw, scales, zeros)
                output = silu_and_mul(projected)
                original = previous(projected.unsqueeze(0)).reshape(m, activ_width)
                assert original.data_ptr() == projected.data_ptr() and original.stride() == (gate_width, 1)
                if not output.is_contiguous() or not torch.equal(output.view(torch.int16), original.view(torch.int16)):
                    raise RuntimeError(f'Compact SiLU differs from the installed activation at layer {i}, rows {m}')
                del x, projected, original, output
            checks.append(dict(layer=i, rows_bitwise_equal_after_silu=CHECK_ROWS, weight_bytes=0))

            def activation(x, native=previous, layer=i):
                rows = x.numel() // x.shape[-1]
                if not (low <= rows <= high) or model.ctx_mgr.current_context().is_decoding:
                    return native(x)
                value = silu_and_mul(x.flatten(0, -2))
                counts[layer] += 1
                return value.reshape((*x.shape[:-1], activ_width))

            mlp.act_fn.forward = activation

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    marlin.bind(model, baseline)
    packing_file = model._fix_dir / 'w4a16_marlin_install.json'
    packing = read(packing_file)
    assert packing['extra_resident_bytes'] == MARLIN_BYTES
    model._fix_write('w4a16_combo0compact_install.json', dict(
        method=model._method, weights_sha256=baseline['model_weights_sha256'], original_w4_retained=True,
        selection=SELECTION, selection_sha256=digest(ROOT / SELECTION),
        active_gate_backend='native_w4_projection_contiguous_silu', gate_layers=[], compact_layers=checks,
        gate_cache_mib=0, marlin_cache_mib=packing['extra_resident_mib'], combined_bytes=MARLIN_BYTES,
        marlin_install_sha256=digest(packing_file), cuda_free_before_mib=free/2**20,
        cuda_total_mib=card/2**20, cuda_free_after_mib=torch.cuda.mem_get_info()[0]/2**20))
    previous_flush = model._fix_flush

    def flush():
        if model._fix_steps:
            prefill = [step['rows'] for step in model._fix_steps if step['phase'] == 'prefill']
            eligible_count = sum(low <= rows <= high for rows in prefill)
            assert counts == [eligible_count] * 36
            model._fix_write(f'w4a16_combo0compact_request_{model._fix_index:04d}.json', dict(
                index=model._fix_index, prefill_rows=prefill, compact_calls_by_layer=list(counts),
                selected_dense_gate_projections=0, compact_silu_after_native_gate=sum(counts)))
        counts[:] = [0] * 36
        return previous_flush()

    model._fix_flush = flush
