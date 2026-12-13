"""Quantization x token pruning with native decode graphs and a reference eager path.

Prefill reuses the previously audited selectors, DeepStack handling and compact
KV layouts. Graph decode always has two KV-length streams, including synthetic
capture (removed=0). A persistent CUDA scalar supplies each request's removed
count, so a graph captured before images cannot freeze a previous request's mask.
No installed package or historical experiment source is changed.
"""
import copy
import hashlib
import json
import os
from types import MethodType

import torch
from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLForConditionalGeneration
from navigation_repair_runtime import NavigationRepairModel
from navigation_stage2_runtime import Stage2Qwen3VLForConditionalGeneration, STATE_KEY, _scalar
from navigation_awq_dart_runtime import AwqDartQwen3VLForConditionalGeneration


class NavigationComboModel(NavigationRepairModel):
    def __init__(self, *args, **kwargs):
        self._combo_token = os.environ['PROJECT2_COMBO_TOKEN']
        assert self._combo_token in ('none', 'dart', 'sparsevlm')
        self._combo_reference = os.environ.get('PROJECT2_COMBO_REFERENCE', '0') == '1'
        super().__init__(*args, **kwargs)
        self._combo_removed = torch.zeros(1, dtype=torch.int64, device=self.language_model.embed_tokens.weight.device)
        self._combo_image_count = 0
        self._combo_prefill_hooks = []
        if self._combo_token == 'none':
            return
        self._dart_keep = .75
        self._prune_layer = 3 if self._combo_token == 'sparsevlm' else 2
        self._dart_hook = self.language_model.layers[self._prune_layer-1].self_attn.apply_rotary_pos_emb.register_forward_hook(
            self._capture_post_rotary_key)
        owner = self

        def language_forward(language, *a, **kw):
            if owner._fix_current_step is not None and owner._fix_current_step['phase'] == 'prefill':
                return owner._fix_time('language', lambda: owner._combo_language(language, *a, **kw))
            return owner._combo_language(language, *a, **kw)

        self.language_model.forward = MethodType(language_forward, self.language_model)

    def _precision_evidence(self):
        return dict(super()._precision_evidence(), token_method=self._combo_token,
                    token_keep_ratio=1. if self._combo_token == 'none' else .75)

    def _write_json(self, stem, data):
        if data.get('event') == 'runtime_initialized':
            data = dict(data, scope='Combo prefill plus graph-safe compact decode; eager reference selectable',
                        native_forward_without_stage2_state=self._combo_token == 'none',
                        token_method=self._combo_token, token_keep_ratio=1. if self._combo_token == 'none' else .75)
        if data.get('event') == 'image_prefill':
            data = dict(data, actual_mode=self._combo_token, prune_before_layer_index=self._prune_layer,
                        request_index=self._fix_index)
            if self._combo_image_count > 2:
                kept = data.pop('kept_original_positions')
                data['kept_original_positions_sha256'] = hashlib.sha256(json.dumps(kept).encode()).hexdigest()
                execution = data.get('awq_execution')
                if execution and 'module_calls' in execution:
                    execution = dict(execution)
                    rows = execution.pop('module_calls')
                    execution['module_calls_sha256'] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                    data['awq_execution'] = execution
        # Bypass the old native-only scope override for this new adapter.
        return Stage2Qwen3VLForConditionalGeneration._write_json(self, stem, data)

    def _awq_execution(self, lower_rows, upper_rows):
        if not self._is_quant:
            return None
        assert self._awq_loaded_weights == self._awq_expected_weights
        assert set(self._awq_calls) == set(self._awq_objects)
        rows = []
        for entry in self._awq_inventory['modules']:
            expected = lower_rows if entry['layer_index'] < self._prune_layer else upper_rows
            assert self._awq_calls[entry['name']] == [expected], (entry['name'], self._awq_calls[entry['name']], expected)
            rows.append(dict(name=entry['name'], layer_index=entry['layer_index'], rows=expected, calls=1))
        return dict(verified=True, module_count=len(rows), loaded_quantized_tensor_count=len(self._awq_loaded_weights),
                    prune_layer=self._prune_layer, module_calls=rows)

    def _capture_post_rotary_key(self, module, args, output):
        if self._combo_token == 'sparsevlm':
            return Stage2Qwen3VLForConditionalGeneration._capture_post_rotary_key(self, module, args, output)
        if self._dart_active is not None and self._dart_active['prefill']:
            self._dart_post_key = output[1].detach().clone()

    def update_model_metas(self, past_key_values, inputs_embeds=None, context=None):
        if self._combo_token == 'none':
            return super().update_model_metas(past_key_values, inputs_embeds, context)
        result = Stage2Qwen3VLForConditionalGeneration.update_model_metas(self, past_key_values, inputs_embeds, context)
        state = result[0].get(STATE_KEY)
        if context.is_decoding and state is not None and not self._combo_reference:
            q_len, kv_len = self._validate_context(context)
            assert q_len == 1 and kv_len == state['original_len'] + state['decode_calls'] + 1
            if not state['first_decode_logged']:
                semantic = context.mrope_position_ids.detach().cpu().reshape(3, -1)
                expected = context.position_ids.detach().cpu().reshape(1, -1) + _scalar(result[0]['mrope_delta'])
                assert torch.equal(semantic, expected.expand_as(semantic))
                self._write_json('first_decode_'+state['trace_id'], dict(event='first_decode_metadata',
                    request_index=self._fix_index, trace_id=state['trace_id'], original_positions_preserved=True,
                    lower_layer_kv_length=kv_len, upper_layer_kv_length=kv_len-state['removed'],
                    removed=state['removed'], persistent_removed_buffer=int(self._combo_removed.item()),
                    scope='Metadata checked before replay; timing receipt verifies actual graph execution'))
                assert int(self._combo_removed.item()) == state['removed']
                state['first_decode_logged'] = True
            state['decode_calls'] += 1
        return result

    def forward(self, *args, **kwargs):
        if self._combo_token == 'none' or not self._fix_execution_verified:
            return super().forward(*args, **kwargs)
        image = kwargs.get('pixel_values') is not None
        if image or self._combo_reference:
            if image:
                self._combo_image_count += 1
                if self._is_quant and not self._combo_prefill_hooks:
                    self._combo_prefill_hooks = [m.register_forward_pre_hook(self._awq_call_hook(n))
                                                for n, m in self._awq_objects.items()]
            self._fix_python_forwards += 1
            value = Stage2Qwen3VLForConditionalGeneration.forward(self, *args, **kwargs)
            if image:
                state = self.ctx_mgr.current_context().model_metas[0][STATE_KEY]
                assert state['removed'] > 0 and state['retained_len'] == state['original_len']-state['removed']
                self._combo_removed.fill_(state['removed'])
            return value
        return super().forward(*args, **kwargs)

    def _combo_language(self, language, *args, **kwargs):
        if self._dart_active is not None:
            if self._combo_token == 'dart':
                return AwqDartQwen3VLForConditionalGeneration._language_forward(self, language, *args, **kwargs)
            quant_method = self._method
            self._method = 'sparsevlm'
            try:
                return Stage2Qwen3VLForConditionalGeneration._language_forward(self, language, *args, **kwargs)
            finally:
                self._method = quant_method
        context = self.ctx_mgr.current_context()
        if context.is_decoding and not self._combo_reference:
            return self._compact_decode(language, *args, **kwargs)
        return self._dart_native_language_forward(*args, **kwargs)

    def _compact_decode(self, language, input_ids=None, position_ids=None, past_key_values=None,
                        attn_metadata=None, inputs_embeds=None, mrope_position_ids=None,
                        visual_pos_masks=None, deepstack_visual_embeds=None):
        assert deepstack_visual_embeds is None and attn_metadata.is_decoding
        hidden = language.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        rotary_ids = position_ids if mrope_position_ids is None else mrope_position_ids.unsqueeze(1)
        cos, sin = language.rotary_emb(hidden, rotary_ids)
        upper = copy.copy(attn_metadata)
        # Both fill_kv_cache and paged_attention read this tensor. Original
        # scheduler lengths, block tables and semantic mRoPE remain untouched.
        upper.kv_seqlens = attn_metadata.kv_seqlens - self._combo_removed
        residual = None
        for index, layer in enumerate(language.layers):
            hidden, residual = layer(hidden, rotary_pos_emb=(cos[0], sin[0]),
                past_key_value=past_key_values[index], residual=residual,
                attn_metadata=attn_metadata if index < self._prune_layer else upper)
        value = language.norm(hidden, residual)
        return value[0] if isinstance(value, tuple) else value
