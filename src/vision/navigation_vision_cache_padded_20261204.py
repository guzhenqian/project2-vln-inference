"""Independent padded approximate-numeric CPU image cache for the frozen W4A8 arm.

Image/token/DeepStack contents and FP16 dtypes are retained. Changing the native
visual batch shape is NOT bitwise exact. This separately preregistered candidate
uses explicit feature-error gates; navigation quality is a separate experiment.
Only install() imports model libraries; importing this file is CPU/stdlib only.
"""
from contextvars import ContextVar
import functools
import hashlib
import json
import os
from pathlib import Path
import time
from types import MethodType

import navigation_latency_vision_cpu_cache_v2_20261120 as legacy
from navigation_vision_cache_padding_20261204 import cached_visual, cache_eligible, PAD_BUCKETS, NATIVE_GRID

GUARDS = legacy.GUARDS
HELPER_SHA = '0d158240215b5829f7a19c6397961592bb5419f05af3a559e9fdf76d8aea3f18'
COMPARATOR_SHA = 'b5d1f66b9ef9d54e7393866e4d35c444d35b1d35cd4fb5f3c07db14bf3775a75'
IDENTITY_KEY = '_navigation_vision_identity_padded_20261204'
PRIVATE_KWARG = '_navigation_vision_identities_padded_20261204'
CAPACITY = 200
MAX_ABS_ERROR = 0.0625
MAX_RELATIVE_L2 = 0.002
_ACTIVE = ContextVar('navigation_vision_cache_padded_20261204', default=None)
_INSTALLED = False
_MODE = None
_MODULE_SHA = None
_PROCESSOR_RECEIPTS = set()
require = legacy.require
canonical = legacy.canonical
sha = legacy.sha
read = legacy.read


def contract(mode):
    require(mode in ('off', 'cpu'), 'Explicit cache mode required')
    return dict(schema='navigation_vision_cache_padded_20261204/v2', mode=mode,
        storage='cpu_pageable', capacity=CAPACITY,
        padding_buckets=list(PAD_BUCKETS), supported_grid=list(NATIVE_GRID),
        eligibility='Only nine-image uniform natural-grid requests cache; other native batch shapes bypass without population',
        padding='Repeat missing images only inside visual encoder; discard dummy outputs before original language slots',
        partial_masks='prefix, suffix, even-odd permutation for every miss count1..8; retain mixed cache provenance',
        numerical_semantics='approximate FP16 visual batch-shape reuse; NOT bitwise exact',
        max_abs_error=MAX_ABS_ERROR, max_relative_l2=MAX_RELATIVE_L2,
        require_copy_only_bitwise=True, require_native_repeat_bitwise=True,
        partial_miss_gate=list(range(1, 9)),
        feature_arrays=['main', 'deepstack0', 'deepstack1', 'deepstack2'],
        key='trusted decoded RGB + full processor configuration/source + grid + full checkpoint/config + dtype',
        epoch_file='vision_cache_epoch.json',
        epoch_policy='controller writes epoch before every actual environment reset; model clears when epoch changes',
        transfer='blocking D2H/H2D on original stream; cache costs remain in real HTTP',
        vision_timer='vision and vision_cache_total both cover native misses, feature copies and assembly; RGB hashing stays in HTTP',
        validation='excluded natural input warmups 0/1 only; no duplicate visual comparison during formal requests',
        preserve_all_image_tokens=True, preserve_native_language_and_mrope=True,
        no_token_compression=True, no_prefix_kv_cache=True,
        independent_navigation_quality_gate_required=True)


def write(directory, name, payload):
    value = dict(payload, mode=_MODE, patch_module_sha256=_MODULE_SHA,
                 guarded_source_sha256=GUARDS, pid=os.getpid(), time_ns=time.time_ns())
    with (directory / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def approximate_pass(comparison):
    """Do not mutate the strict comparator's bitwise verdict."""
    return len(comparison['features']) == 4 and all(
        r['metadata_equal'] and r['finite'] and r['distinct_storage']
        and r['max_abs_error'] is not None and r['relative_l2'] is not None
        and 0 <= r['max_abs_error'] <= MAX_ABS_ERROR
        and 0 <= r['relative_l2'] <= MAX_RELATIVE_L2
        for r in comparison['features'])


class State:
    def __init__(self, model):
        self.model = model
        self.directory = Path(os.environ['PROJECT2_STAGE2_RUN_DIR'])
        launch = read(self.directory / 'launch.json')
        self.contract = launch['vision_cache_contract']
        require(self.contract == contract(_MODE), 'Launch cache contract changed')
        require(not model.visual.training and model.visual.spatial_merge_size == 2
                and len(model.visual.deepstack_visual_indexes) == 3, 'Unexpected visual layout/mode')
        self.identity = dict(checkpoint_sha256=launch['model_weights_sha256'],
            model_config_sha256=launch['model_config_sha256'],
            guarded_source_sha256=GUARDS, engine_dtype=launch['engine']['dtype'],
            cache_patch_sha256=_MODULE_SHA)
        self.lru = legacy.CpuLRU(CAPACITY)
        self.last_index = -1
        self.epoch = None
        self.generation = 0
        self.pending = None
        self.numeric_passed = set()
        write(self.directory, 'vision_cache_model_install.json', dict(kind='model_install',
            contract=self.contract, identity=self.identity,
            actual_model_class=type(model).__module__+'.'+type(model).__qualname__))

    def begin(self, grids, input_tokens):
        if self.pending is not None:
            write(self.directory, f'vision_cache_request_{self.pending["request_index"]:04d}.json', self.pending)
            self.pending = None
        index = self.model._fix_index
        require(index == self.last_index + 1, 'Reordered/chunked visual request')
        numerical = index in (0, 1)
        if numerical:
            plan = self.model._fix_plan
            require(isinstance(plan, list) and len(plan) > index
                and plan[index] == dict(phase='input_warmup', sample=index, tokens=0, repeat=0),
                'Numerical gate requires registered excluded natural warmup')
            require(len(grids) == (2 if index == 0 else 9), 'Unexpected warmup image count')
            receipt = read(self.directory / f'input_{input_tokens}.json')
            require(receipt['request_index'] == index, 'Natural input SHA receipt mismatch')
        if _MODE == 'cpu' and not numerical:
            require(self.numeric_passed == {0, 1}, 'Both feature gates must pass before formal use')
        epoch_path = self.directory / 'vision_cache_epoch.json'
        if epoch_path.is_file():
            raw = epoch_path.read_bytes()
            control = json.loads(raw)
            require(isinstance(control, dict) and 'epoch' in control, 'Malformed cache epoch')
            epoch = control['epoch']
            require(isinstance(epoch, (str, int)) and not isinstance(epoch, bool), 'Invalid cache epoch')
            epoch_identity = canonical(epoch).decode()
            epoch_sha = sha(raw)
        else:
            require(numerical or _MODE == 'off', 'Formal cache request lacks real environment epoch')
            epoch_identity, epoch_sha = 'excluded_input_warmup', None
        if epoch_identity != self.epoch:
            before = self.lru.clear()
            self.epoch = epoch_identity
            self.generation += 1
            write(self.directory, f'vision_cache_reset_{index:04d}.json', dict(kind='actual_cache_clear',
                request_index=index, epoch=epoch_identity, epoch_sha256=epoch_sha,
                generation=self.generation, before=before,
                after=dict(entries=len(self.lru.entries), bytes=self.lru.bytes)))
        self.last_index = index
        return dict(state=self, request_index=index, grids=grids, numerical=numerical,
                    epoch=epoch_identity, epoch_sha256=epoch_sha, stats=None)

    def finish(self, context):
        require(context['stats'] is not None, 'Visual wrapper did not run')
        self.pending = dict(kind='request_execution', request_index=context['request_index'],
            epoch=context['epoch'], epoch_sha256=context['epoch_sha256'], generation=self.generation,
            cache_entries=len(self.lru.entries), cache_bytes=self.lru.bytes,
            cache_capacity=self.lru.capacity,
            numerical_gate='passed_excluded_warmup' if context['numerical'] and _MODE == 'cpu'
                else 'not_performed_for_this_request',
            completed_host_model_forward=True, **context['stats'])


def _install_visual(model, state):
    original = model.visual.forward

    @functools.wraps(original)
    def visual(self, pixels, cu_seqlens, rotary_pos_emb, pos_embeds):
        context = _ACTIVE.get()
        require(context is not None and context['state'] is state, 'Missing cache model context')

        def native():
            return original(pixels, cu_seqlens=cu_seqlens,
                            rotary_pos_emb=rotary_pos_emb, pos_embeds=pos_embeds)

        def cached():
            return cached_visual(original, state, context['grids'], context['identities'],
                pixels, cu_seqlens, rotary_pos_emb, pos_embeds)

        def operation():
            if _MODE == 'off':
                output = native()
                context['stats'] = dict(image_slots=len(context['grids']), native_vision_forward_calls=1,
                    no_rgb_hash_or_feature_cache=True, output_features=legacy.describe_features(output))
                return output
            if not context['numerical']:
                output, context['stats'] = cached()
                return output
            from navigation_latency_vision_qmax_20261120 import _compare_features
            # These synchronizing comparisons are confined to excluded warmups.
            state.lru.clear()
            reference = native()
            repeated = native()
            native_repeat = _compare_features(reference, repeated)
            del repeated
            copied = tuple(t.detach().to('cpu').to(t.device) for t in legacy.flatten_features(reference))
            copy_only = _compare_features(reference, (copied[0], list(copied[1:])))
            del copied
            candidate, stats = cached()
            cold = _compare_features(reference, candidate)
            all_hit, all_stats = cached()
            all_hit_comparison = _compare_features(reference, all_hit)
            del all_hit
            require((all_stats['encoded_distinct_misses'] == 0 and all_stats['native_vision_forward_calls'] == 0)
                    if cache_eligible(context['grids']) else all_stats['native_vision_forward_calls'] == 1,
                    'Unexpected all-hit or native-bypass encoder route')
            gates = []
            unique_keys = list(dict.fromkeys(stats['ordered_key_sha256']))
            if context['request_index'] == 1:
                require(len(unique_keys) == 9, 'Nine-image warmup must contain nine distinct images')
                require(cache_eligible(context['grids']), 'Expected supported natural nine-image grid')
                orders = [('prefix', list(range(9))), ('suffix', list(reversed(range(9)))),
                          ('even_odd', [0,2,4,6,8,1,3,5,7])]
                for mask_name, order in orders:
                    for missing in range(1, 9):
                        selected = order[:missing]
                        state.lru.discard_for_numeric_gate([unique_keys[i] for i in selected])
                        partial, partial_stats = cached()
                        checked = _compare_features(reference, partial)
                        gates.append(dict(mask=mask_name, missing_slots=selected, distinct_misses=missing,
                            execution=partial_stats, comparison=checked, approximate_passed=approximate_pass(checked)))
                        require(partial_stats['encoded_distinct_misses'] == missing
                                and partial_stats['historical_hit_distinct'] == 9-missing
                                and partial_stats['native_encoded_image_slots'] == next(n for n in PAD_BUCKETS if n >= missing),
                                'Padded partial-hit gate executed wrong layout')
                        del partial
                mixed, mixed_stats = cached()
                mixed_comparison = _compare_features(reference, mixed)
                gates.append(dict(mask='all_hit_after_mixed_shapes', distinct_misses=0, missing_slots=[],
                    execution=mixed_stats, comparison=mixed_comparison,
                    approximate_passed=approximate_pass(mixed_comparison)))
                require(mixed_stats['native_vision_forward_calls'] == 0, 'Mixed all-hit reran encoder')
                del mixed
            passed = (native_repeat['passed'] and copy_only['passed'] and approximate_pass(cold)
                      and approximate_pass(all_hit_comparison) and all(g['approximate_passed'] for g in gates))
            write(state.directory, f'vision_cache_numeric_{context["request_index"]:04d}.json',
                dict(kind='approximate_feature_gate', passed=passed, contract=state.contract,
                     original_grids=context['grids'], cold_execution=stats,
                     native_repeat_bitwise=native_repeat, copy_only_bitwise=copy_only,
                     reference_vs_cold=cold, reference_vs_all_hit=all_hit_comparison,
                     all_hit_execution=all_stats, partial_hit_gates=gates,
                     strict_bitwise_candidate=cold['passed'] and all_hit_comparison['passed']
                         and all(g['comparison']['passed'] for g in gates),
                     scope='Excluded visual-only comparisons; not a navigation-quality verdict'))
            require(passed, 'Approximate feature gate failed; candidate stopped without relaxing thresholds')
            state.numeric_passed.add(context['request_index'])
            context['stats'] = stats
            return candidate

        # Outer vision event deliberately replaces the native misses-only event.
        # It is also present on all-hit requests; old timing auditors remain valid.
        return model._fix_time('vision_cache_total', lambda: model._fix_time('vision', operation))

    model.visual.forward = MethodType(visual, model.visual)


def install(mode):
    global _INSTALLED, _MODE, _MODULE_SHA
    require(mode in ('off', 'cpu'), 'Explicit cache mode required')
    if _INSTALLED:
        require(mode == _MODE, 'Cache mode cannot change after installation')
        return True
    from lmdeploy.pytorch.models import qwen3_vl, qwen2_5_vl
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    root = Path(qwen3_vl.__file__).parents[3]
    for path, expected in GUARDS.items():
        require(sha((root/path).read_bytes()) == expected, 'Native source guard failed: '+path)
    require(sha(Path(legacy.__file__).read_bytes()) == HELPER_SHA, 'Legacy cache helper changed')
    require(sha(Path(__file__).with_name('navigation_latency_vision_qmax_20261120.py').read_bytes())
            == COMPARATOR_SHA, 'Strict comparison helper changed')
    _MODE, _MODULE_SHA = mode, sha(Path(__file__).read_bytes())
    model_type = qwen3_vl.Qwen3VLForConditionalGeneration
    for function, relative in ((model_type.forward, 'lmdeploy/pytorch/models/qwen3_vl.py'),
            (model_type.prepare_inputs_for_generation, 'lmdeploy/pytorch/models/qwen3_vl.py'),
            (Qwen3VLModel.preprocess, 'lmdeploy/vl/model/qwen3.py'),
            (qwen2_5_vl.Qwen2_5_VLInputProcessor.preprocess_input, 'lmdeploy/pytorch/models/qwen2_5_vl.py')):
        require(Path(function.__code__.co_filename).resolve() == (root/relative).resolve(),
                'Unexpected earlier wrapper at cache hook: '+function.__qualname__)
    if mode == 'cpu':
        original_preprocess = Qwen3VLModel.preprocess

        @functools.wraps(original_preprocess)
        def preprocess(self, messages, mm_processor_kwargs=None):
            processor = self.processor.image_processor
            require(type(processor).__name__ == 'Qwen2VLImageProcessorFast', 'Unexpected image processor')
            configuration = dict(configuration=processor.to_dict(),
                effective_size=self.get_processor_args(mm_processor_kwargs), mm_processor_kwargs=mm_processor_kwargs,
                processor_class=type(processor).__module__+'.'+type(processor).__qualname__,
                guarded_source_sha256=GUARDS)
            processor_sha = sha(canonical(configuration))
            identities = []
            for image, _parameters in self.collect_images(messages):
                rgb = image.convert('RGB')
                try:
                    raw = rgb.tobytes()
                    identities.append(dict(rgb_sha256=sha(raw), rgb_size=list(rgb.size), rgb_mode='RGB',
                        rgb_bytes=len(raw), processor_sha256=processor_sha))
                finally:
                    rgb.close()
            result = original_preprocess(self, messages, mm_processor_kwargs)
            groups = [m['content'] for m in result if m['role'] == 'preprocess']
            require(len(groups) == 1 and len(groups[0]) == len(identities), 'RGB/preprocess alignment mismatch')
            for item, identity in zip(groups[0], identities):
                grid = item['image_grid_thw']
                require(grid.device.type == 'cpu' and tuple(grid.shape) == (1, 3), 'Invalid native grid')
                values = grid.tolist()[0]
                require(values[0] == 1 and item['pixel_values'].shape[0] == values[0]*values[1]*values[2],
                        'Processed image/grid mismatch')
                item[IDENTITY_KEY] = dict(identity, native_grid=values)
            if processor_sha not in _PROCESSOR_RECEIPTS:
                write(Path(os.environ['PROJECT2_STAGE2_RUN_DIR']), f'vision_cache_processor_{processor_sha}.json',
                      dict(kind='trusted_actual_RGB_processor', processor_sha256=processor_sha,
                           configuration=configuration))
                _PROCESSOR_RECEIPTS.add(processor_sha)
            return result

        Qwen3VLModel.preprocess = preprocess
        original_processor = qwen2_5_vl.Qwen2_5_VLInputProcessor.preprocess_input

        @functools.wraps(original_processor)
        def processor(self, input_ids, input_multimodals=None, **kwargs):
            result = original_processor(self, input_ids, input_multimodals, **kwargs)
            if not input_multimodals:
                return result
            images = result.input_multimodals['image']
            require(len(images) == len(input_multimodals), 'Multimodal identity count changed')
            for source, target in zip(input_multimodals, images):
                require(IDENTITY_KEY in source and target.data.device.type == 'cpu', 'Missing trusted RGB identity')
                target.meta[IDENTITY_KEY] = source[IDENTITY_KEY]
            return result

        qwen2_5_vl.Qwen2_5_VLInputProcessor.preprocess_input = processor
        original_prepare = model_type.prepare_inputs_for_generation

        @functools.wraps(original_prepare)
        def prepare(self, past_key_values, inputs_embeds=None, context=None):
            result = original_prepare(self, past_key_values, inputs_embeds, context)
            if result.get('pixel_values') is not None:
                images = [image for group in context.input_multimodals for image in group.get('image', [])]
                result[PRIVATE_KWARG] = [image.meta[IDENTITY_KEY] for image in images]
            return result

        model_type.prepare_inputs_for_generation = prepare
    original_forward = model_type.forward

    @functools.wraps(original_forward)
    def forward(self, input_ids, position_ids, past_key_values, attn_metadata=None, inputs_embeds=None,
                mrope_position_ids=None, pixel_values=None, vis_cu_seqlens=None, vis_pos_emb=None,
                image_mask=None, pos_embeds=None, grid_thw=None, **kwargs):
        identities = kwargs.pop(PRIVATE_KWARG, None)
        native = dict(attn_metadata=attn_metadata, inputs_embeds=inputs_embeds,
            mrope_position_ids=mrope_position_ids, pixel_values=pixel_values, vis_cu_seqlens=vis_cu_seqlens,
            vis_pos_emb=vis_pos_emb, image_mask=image_mask, pos_embeds=pos_embeds, grid_thw=grid_thw, **kwargs)
        if pixel_values is None:
            return original_forward(self, input_ids, position_ids, past_key_values, **native)
        require(inputs_embeds is None, 'External image embeds would bypass native DeepStack')
        require(grid_thw.device.type == 'cpu' and grid_thw.shape[1] == 3, 'Expected native CPU image grids')
        grids = grid_thw.tolist()
        require(2 <= len(grids) <= 9 and all(t == 1 and h > 0 and w > 0 for t,h,w in grids),
                'Unsupported static-image request')
        if not hasattr(self, '_navigation_vision_state_padded_20261204'):
            state = State(self)
            _install_visual(self, state)
            self._navigation_vision_state_padded_20261204 = state
        state = self._navigation_vision_state_padded_20261204
        context = state.begin(grids, input_ids.numel())
        if mode == 'cpu':
            require(identities is not None and [i['native_grid'] for i in identities] == grids,
                    'Trusted identities and actual native grids differ')
            context['identities'] = identities
        token = _ACTIVE.set(context)
        try:
            output = original_forward(self, input_ids, position_ids, past_key_values, **native)
        finally:
            _ACTIVE.reset(token)
        state.finish(context)
        return output

    model_type.forward = forward
    _INSTALLED = True
    return True
