"""Prefill-only same-recipe W4A8 candidates on the frozen repair model.

The first synthetic forward and all decode/capture calls keep the old W4A8
implementation. Candidate selection is offline and checkpoint/source bound.
No historical module or checkpoint file is modified by this adapter.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from types import MethodType

import torch

from navigation_repair_runtime import NavigationRepairModel, WB, AB, EXTENSION


def _memory():
    free, total = torch.cuda.mem_get_info()
    return dict(allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                max_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_reserved_bytes=torch.cuda.max_memory_reserved(),
                device_free_bytes=free, device_total_bytes=total)


class W4A8OptimizedPrefillModel(NavigationRepairModel):
    def __init__(self, *args, **kwargs):
        self._opt_ready = False
        self._opt_installed = False
        self._opt_calls = Counter()
        self._opt_capture_calls = Counter()
        self._opt_request_start = Counter()
        self._opt_route_audit = os.environ.get('PROJECT2_W4A8_OPT_ROUTE_AUDIT', 'summary')
        if not EXTENSION or (WB, AB) != (4, 8):
            raise ValueError('This adapter requires original W4A8 arithmetic')
        super().__init__(*args, **kwargs)

    def _precision_evidence(self):
        return dict(super()._precision_evidence(),
                    activation_recipe='dynamic_per_token_symmetric_maxabs_narrow_range',
                    prefill_kernel='navigation_w4a8_opt_kernels_20261130',
                    decode_kernel='original balanced W4A8',
                    launch_policy='offline selected, startup warmed, then frozen',
                    weight_requantization=False)

    def forward(self, *args, **kwargs):
        first = not self._fix_execution_verified
        if first:
            if self._opt_ready:
                raise RuntimeError('Unexpected repeated first-forward preparation')
            self._prepare_opt()
        # The original synthetic forward verifies loaded weights and every old
        # backend invocation before any module receives the new dispatch wrapper.
        result = super().forward(*args, **kwargs)
        if first:
            self._install_dispatch()
        return result

    def _prepare_opt(self):
        import navigation_precision_repair_kernels as old
        import navigation_w4a8_opt_kernels_20261130 as candidate
        from navigation_stage2_common import digest

        started = time.perf_counter()
        table_path = Path(os.environ['PROJECT2_W4A8_OPT_TABLE']).resolve()
        table = json.loads(table_path.read_text(encoding='utf-8'))
        launch = json.loads((self._fix_dir / 'launch.json').read_text(encoding='utf-8'))
        kernel_sha = digest(Path(candidate.__file__))
        if (table['algorithm'] != self._method or
                table['model_weights_sha256'] != launch['model_weights_sha256'] or
                table['kernel_sha256'] != kernel_sha):
            raise ValueError('Selection table checkpoint/algorithm/kernel identity mismatch')
        self._opt_shapes = {}
        for row in table['shapes']:
            key = (int(row['m']), int(row['k']), int(row['n']))
            if key in self._opt_shapes:
                raise ValueError(f'Duplicate selected shape {key}')
            config = dict(row['config'])
            representation = config.pop('representation')
            if representation not in candidate.LAYOUTS:
                raise ValueError('Unknown weight representation')
            self._opt_shapes[key] = (representation, candidate.validated_config(config))
        if not self._opt_shapes:
            raise ValueError('Empty selection table')
        self._opt_bucket_policy = table.get('dispatch_policy', 'exact_measured_m')
        if self._opt_bucket_policy not in ('exact_measured_m', 'representative_17_701_2815'):
            raise ValueError('Unknown explicit dispatch policy')
        self._opt_mandatory = set(table.get('mandatory_prefill_m', [701, 2815]))
        if not {701, 2815}.issubset(self._opt_mandatory):
            raise ValueError('Both fixed-input prefill lengths must be mandatory')
        objects = self._awq_objects
        if len(objects) != 144 or self._awq_loaded_weights != self._awq_expected_weights:
            raise ValueError('Require the complete 144-projection original checkpoint')
        actual_shapes = {(module.qweight.shape[0], module.scales.shape[1])
                         for module in objects.values()}
        if len(actual_shapes) != 4:
            raise ValueError('Expected exactly four fused projection shapes')
        if any((k, n) not in actual_shapes for _, k, n in self._opt_shapes):
            raise ValueError('Selection table includes a foreign projection shape')
        required_m = self._opt_mandatory | ({17, 701, 2815}
                         if self._opt_bucket_policy == 'representative_17_701_2815' else set())
        if any((m, k, n) not in self._opt_shapes for m in required_m for k, n in actual_shapes):
            raise ValueError('Missing mandatory prefill projection configuration')
        self._opt_prepared = {}
        before_memory = _memory()
        pointers = set()
        weight_receipts = []
        # Prepare ALL old decode geometries before freezing. The candidate may
        # share the original JIT with new tile choices, so neither freeze guard
        # may be enabled until candidate preparation has also completed.
        for module in objects.values():
            old.prepare_projection(module.qweight, module.scales, module.qzeros, 4, 8)
        warm_keys = set()
        with torch.inference_mode():
            for name, module in objects.items():
                if module.qweight.data_ptr() in pointers:
                    raise ValueError('Unexpected shared projection weight allocation')
                pointers.add(module.qweight.data_ptr())
                k, n = module.qweight.shape[0], module.scales.shape[1]
                relevant = [(key, spec) for key, spec in self._opt_shapes.items()
                            if key[1:] == (k, n)]
                layouts = sorted({layout for _, (layout, _) in relevant})
                for layout in layouts:
                    prepared = candidate.prepare_weight(module.qweight, module.scales,
                                                        module.qzeros, layout=layout)
                    self._opt_prepared[(name, layout)] = prepared
                    weight_receipts.append(dict(module=name, **prepared.receipt()))
                for (m, _, _), (layout, config) in relevant:
                    warm_key = (m, k, n, layout, tuple(sorted(config.items())))
                    if warm_key in warm_keys:
                        continue
                    x = torch.zeros((m, k), dtype=torch.float16, device=module.qweight.device)
                    output = candidate.linear(x, self._opt_prepared[(name, layout)], config)
                    del x, output
                    warm_keys.add(warm_key)
        torch.cuda.synchronize()
        self._repair_kernel_table = old.freeze()
        frozen = candidate.freeze()
        self._opt_module_names = set(objects)
        self._opt_setup_receipt = dict(
            algorithm=self._method, checkpoint_sha256=launch['model_weights_sha256'],
            selection_path=str(table_path), selection_sha256=digest(table_path),
            kernel_sha256=kernel_sha, dispatch_policy=self._opt_bucket_policy,
            mandatory_prefill_m=sorted(self._opt_mandatory),
            actual_projection_count=len(objects), selected_shape_count=len(self._opt_shapes),
            weight_requantization=False, original_weight_tensors_retained=True,
            additional_weight_bytes=sum(p['additional_resident_bytes']
                                        for p in weight_receipts),
            prepared_weights=weight_receipts, preparation_seconds=time.perf_counter()-started,
            memory_before=before_memory, memory_after=_memory(), frozen_candidate=frozen,
            decode_route='original balanced W4A8; original graph capture',
            unsupported_prefill='explicit counted original fallback only outside mandatory M',
            compile_policy='old decode and every selected prefill configuration warmed before both freezes')
        self._opt_ready = True

    def _resolve(self, m, k, n):
        if self._opt_bucket_policy == 'representative_17_701_2815':
            if not 1 <= m <= 3072:
                raise ValueError('Prefill length outside the declared full-prefill scope')
            representative = 17 if m <= 64 else 701 if m <= 1758 else 2815
            return self._opt_shapes[(representative, k, n)]
        return self._opt_shapes.get((m, k, n))

    def _install_dispatch(self):
        if not self._opt_ready or self._opt_installed:
            raise RuntimeError('Invalid candidate installation lifecycle')
        import navigation_w4a8_opt_kernels_20261130 as candidate
        for name, module in self._awq_objects.items():
            original = module.impl.forward

            def dispatch(impl, x, qweight, scales, qzeros, bias=None,
                         all_reduce=False, group=None, _name=name, _original=original):
                context = self.ctx_mgr.current_context()
                if context is None:
                    raise RuntimeError('Projection lacks a StepContext')
                flat = x.flatten(0, -2).contiguous()
                m, k, n = flat.shape[0], flat.shape[1], scales.shape[1]
                is_decode = bool(context.is_decoding)
                spec = None if is_decode else self._resolve(m, k, n)
                route = 'old_decode' if is_decode else 'candidate_prefill' if spec else 'old_prefill_fallback'
                if not is_decode and m in self._opt_mandatory and spec is None:
                    raise RuntimeError('Mandatory prefill length must not silently fall back')
                self._opt_calls[(route, m, _name)] += 1
                if torch.cuda.is_current_stream_capturing():
                    self._opt_capture_calls[(route, _name)] += 1
                    if not is_decode:
                        raise RuntimeError('Candidate prefill must never enter decode graph capture')
                if spec is None:
                    return _original(x, qweight, scales, qzeros, bias=bias,
                                     all_reduce=all_reduce, group=group)
                if all_reduce or x.dtype != torch.float16:
                    raise ValueError('Candidate is restricted to TP1 and FP16 interfaces')
                layout, config = spec
                result = candidate.linear(flat, self._opt_prepared[(_name, layout)], config)
                if bias is not None:
                    result = result + bias
                result = result.reshape(x.shape[:-1] + (impl.out_features,))
                impl.calls += 1
                return result.unsqueeze(0) if result.ndim == 2 else result

            module.impl.forward = MethodType(dispatch, module.impl)
        self._opt_installed = True
        self._fix_write('w4a8_opt_install.json', self._opt_setup_receipt)

    def _fix_before_step(self, kwargs):
        active = super()._fix_before_step(kwargs)
        if active and self._fix_current_step['phase'] == 'prefill':
            if not self._opt_installed:
                raise RuntimeError('Client prefill occurred before candidate installation')
            self._opt_request_start = self._opt_calls.copy()
        return active

    def _fix_flush(self):
        if not self._fix_steps:
            return super()._fix_flush()
        import navigation_w4a8_opt_kernels_20261130 as candidate
        index = self._fix_index
        steps = list(self._fix_steps)
        delta = self._opt_calls - self._opt_request_start
        prefill_rows = [step['rows'] for step in steps if step['phase'] == 'prefill']
        for m in prefill_rows:
            covered = {name for (route, rows, name), count in delta.items()
                       if route == 'candidate_prefill' and rows == m and count == 1}
            require_candidate = m in self._opt_mandatory or self._opt_bucket_policy != 'exact_measured_m'
            if require_candidate and covered != self._opt_module_names:
                raise RuntimeError('Formal prefill lacks exactly one candidate call per projection')
        captures = {name: count for (route, name), count in self._opt_capture_calls.items()
                    if route == 'old_decode'}
        invalid_capture = {f'{route}/{name}': count
                           for (route, name), count in self._opt_capture_calls.items()
                           if route != 'old_decode'}
        modes = Counter(step.get('execution_mode') for step in steps)
        if modes['replay'] and (set(captures) != self._opt_module_names or invalid_capture):
            raise RuntimeError('Decode graph is not backed by all original W4A8 projections')
        frozen = candidate.snapshot()
        if not frozen['cache_unchanged_since_freeze']:
            raise RuntimeError('Candidate cache changed in a client request')
        by_route = Counter()
        for (route, m, name), count in delta.items():
            by_route[route] += count
        receipt = dict(index=index, prefill_rows=prefill_rows,
                       python_projection_calls_by_route=dict(by_route),
                       candidate_prefill_module_count=len({name for (route, _, name) in delta
                                                          if route == 'candidate_prefill'}),
                       old_decode_capture_module_count=len(captures),
                       unexpected_capture_calls=invalid_capture,
                       outside_graph_execution_modes=dict(modes),
                       compile_cache_unchanged=True,
                       graph_replay_does_not_increment_python_counters=True)
        if self._opt_route_audit == 'full':
            receipt['python_projection_calls'] = [dict(route=route, m=m, module=name, calls=count)
                for (route, m, name), count in sorted(delta.items())]
        super()._fix_flush()
        self._fix_write(f'w4a8_opt_execution_{index:03d}.json', receipt)
