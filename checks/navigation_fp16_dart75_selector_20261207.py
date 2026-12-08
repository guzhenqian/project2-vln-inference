"""Batched CUDA DART selection on native decoder keys and normalized hidden states."""
import math

import torch
from torch.nn import functional as F

from navigation_dart_kv_layout import build_single_batch_metadata, compact_suffix_kv_length
from navigation_dart_selection import ALGORITHM, select_dart_tokens


def select_gpu(keys, hidden, mask, spans, pivots):
    assert keys.is_cuda and hidden.is_cuda and keys.ndim==hidden.ndim==2
    assert mask.device.type=='cpu' and len(mask)==len(keys)==len(hidden)
    # Each image has its own quota. Batch equal-length spans and keep original positions.
    starts_by_length={}
    for index,(start,end) in enumerate(spans):
        starts_by_length.setdefault(end-start,[]).append((index,start))
    device=keys.device
    suffix_start=spans[-1][1]
    norms=keys.float().abs().sum(dim=-1)
    text=norms[suffix_start:].argsort(descending=True,stable=True)[:pivots]+suffix_start
    unit=F.normalize(hidden.float(),dim=-1,eps=1e-8)
    selected=~mask.to(device)
    images=[None]*len(spans)
    text_cpu=text.tolist()
    for length,group in starts_by_length.items():
        starts=torch.tensor([start for _,start in group],device=device)
        positions=starts[:,None]+torch.arange(length,device=device)[None,:]
        vp=norms[positions].argsort(dim=-1,descending=True,stable=True)[:,:pivots]
        ordered=torch.cat((vp+starts[:,None],text.expand(len(group),-1)),dim=1)
        candidates=unit[positions]
        pivot_features=unit[ordered]
        # FP32 elementwise products and FP32 reductions avoid TF32 score rounding.
        # Each round uses the original pivots and excludes previously chosen rows.
        occupied=torch.zeros_like(positions,dtype=torch.bool)
        occupied.scatter_(1,vp,True)
        target=math.ceil(length*.75)
        base,extra=divmod(target-pivots,2*pivots)
        chosen_rounds=[]
        quotas=[]
        for j in range(2*pivots):
            quota=base+int(j<extra)
            scores=(candidates*pivot_features[:,j:j+1]).sum(dim=-1)
            eligible=scores.masked_fill(occupied,float('inf'))
            chosen=eligible.argsort(dim=-1,stable=True)[:,:quota]
            occupied.scatter_(1,chosen,True)
            chosen_rounds.append(chosen+starts[:,None])
            quotas.append(quota)
        selected[positions]=occupied
        # Only integer positions and ranks cross to CPU for the same audit as baseline.
        chunks=torch.cat((ordered,*chosen_rounds),dim=1).tolist()
        for (idx,start),details in zip(group,chunks,strict=True):
            order=details[:2*pivots]
            off=2*pivots
            rounds=[]
            kept=order[:pivots].copy()
            for pivot,quota in zip(order,quotas,strict=True):
                addition=details[off:off+quota]
                kept.extend(addition)
                rounds.append(dict(pivot_index=pivot,quota=quota,selected_indices=addition))
                off+=quota
            assert len(set(kept))==target
            images[idx]=dict(image_index=idx,span=[start,start+length],original_count=length,
                target_count=target,kept_count=target,actual_keep_ratio=target/length,
                visual_pivot_indices=order[:pivots],pivot_order=order,quotas=quotas,
                rounds=rounds,kept_sequence_indices=sorted(kept))
    keep=selected.nonzero().flatten()
    visual=selected[mask.to(device)].nonzero().flatten()
    diag=dict(algorithm=ALGORITHM,implementation='batched_cuda_fp32',mode='selection',requested_keep_ratio=.75,
        visual_pivots=pivots,text_pivots=pivots,budget_rounding='ceil per image',
        sequence_length_before=len(mask),sequence_length_after=keep.numel(),visual_tokens_before=int(mask.sum()),
        visual_tokens_after=visual.numel(),nonvisual_tokens_preserved=int((~mask).sum()),
        text_pool=dict(start=suffix_start,end=len(mask)),text_pivot_indices=text_cpu,images=images)
    return keep,visual,diag


def select_for_request(model, keys, hidden, active):
    pivots=model._dart_gpu_pivots
    keep,visual,diag=select_gpu(keys,hidden,active['mask'],active['spans'],pivots)
    if model._fix_index in (0,1):
        old=select_dart_tokens(keys.cpu().float(),hidden.cpu().float(),active['mask'],active['spans'],
                               keep_ratio=.75,visual_pivots=pivots,text_pivots=pivots)
        ref=old['sequence_keep_indices']
        got=keep.cpu()
        exact=torch.equal(ref,got)
        # Report true agreement for the two excluded warmups. CUDA/CPU summation order
        # can change rankings at nearly tied cosine scores while preserving the budget.
        matching=sum(len(set(a['kept_sequence_indices']) & set(b['kept_sequence_indices']))
                     for a,b in zip(diag['images'],old['diagnostics']['images'],strict=True))
        assert matching>=.99*visual.numel()
        model._fix_write(f'dart_selector_reference_{model._fix_index:04d}.json',
            dict(index=model._fix_index,visual_pivots=pivots,text_pivots=pivots,exact_positions=exact,
                 retained_visual=visual.numel(),matching_visual=matching,
                 suffix_pivots_equal=diag['text_pivot_indices']==old['diagnostics']['text_pivot_indices']))
    return keep,visual,diag


def install_selector(arm,run):
    from navigation_awq_dart_runtime import AwqDartQwen3VLForConditionalGeneration as Adapter
    from navigation_combo_runtime_20261126 import NavigationComboModel
    if arm not in ('selector','combined','combined_p2'):
        return
    NavigationComboModel._dart_gpu_pivots=2 if arm=='combined_p2' else 4
    Adapter._language_forward=gpu_language_forward


def gpu_language_forward(self, language, input_ids=None, position_ids=None,
                      past_key_values=None, attn_metadata=None, inputs_embeds=None,
                      mrope_position_ids=None, visual_pos_masks=None,
                      deepstack_visual_embeds=None):
    active = self._dart_active
    if active is None:
        return self._dart_native_language_forward(
            input_ids=input_ids, position_ids=position_ids, past_key_values=past_key_values,
            attn_metadata=attn_metadata, inputs_embeds=inputs_embeds,
            mrope_position_ids=mrope_position_ids, visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds)
    if inputs_embeds is None:
        inputs_embeds = language.embed_tokens(input_ids)
    hidden_states = inputs_embeds
    if hidden_states.shape[0] != 1:
        raise ValueError('DART supports one packed sequence only')
    rotary_ids = position_ids if mrope_position_ids is None else mrope_position_ids.unsqueeze(1)
    cos, sin = language.rotary_emb(hidden_states, rotary_ids)
    cos, sin = cos[0], sin[0]
    original_shape = hidden_states.shape
    state = active['state']
    upper_metadata = None
    sequence_keep = None
    if active['prefill']:
        if deepstack_visual_embeds is None or len(deepstack_visual_embeds) != 3:
            raise ValueError('DART requires all three native DeepStack feature arrays')
    else:
        upper_metadata = build_single_batch_metadata(
            1, compact_suffix_kv_length(active['kv_length'], state['removed']),
            attn_metadata.block_offsets, is_decoding=True, block_size=active['block_size'])
    residual = None
    for idx, decoder_layer in enumerate(language.layers):
        if idx == 2 and active['prefill']:
            if self._dart_post_key is None:
                raise ValueError('Layer 1 post-key-norm/post-mRoPE keys were not captured')
            # LMDeploy RMSNorm returns a tensor without a residual, and a
            # (tensor, residual) pair with one. DeepStack 1 clears residual.
            norm_result = language.norm(hidden_states.clone(),
                                        None if residual is None else residual.clone())
            normed = norm_result[0] if isinstance(norm_result, tuple) else norm_result
            sequence_keep, visual_keep, diagnostics = select_for_request(
                self, self._dart_post_key.reshape(active['q_length'], -1),
                normed.reshape(active['q_length'], -1).detach(), active)
            keep_cpu = sequence_keep.cpu()
            assert int(keep_cpu[-1]) == active['q_length'] - 1
            hidden_states = hidden_states.index_select(1, sequence_keep)
            if residual is not None:
                residual = residual.index_select(1, sequence_keep)
            cos, sin = cos.index_select(0, sequence_keep), sin.index_select(0, sequence_keep)
            visual_pos_masks = visual_pos_masks.index_select(1, sequence_keep)
            deepstack_visual_embeds = [features.index_select(0, visual_keep)
                                      for features in deepstack_visual_embeds]
            state['retained_len'] = int(keep_cpu.numel())
            state['removed'] = active['q_length'] - state['retained_len']
            active['kept'] = keep_cpu.tolist()
            active['selection'] = diagnostics
            upper_metadata = build_single_batch_metadata(
                state['retained_len'], state['retained_len'], attn_metadata.block_offsets,
                is_decoding=False, block_size=active['block_size'])
            self._dart_post_key = None
        hidden_states, residual = decoder_layer(
            hidden_states, rotary_pos_emb=(cos, sin), past_key_value=past_key_values[idx],
            residual=residual, attn_metadata=attn_metadata if idx < 2 else upper_metadata)
        if deepstack_visual_embeds is not None and idx < len(deepstack_visual_embeds):
            hidden_states = hidden_states + residual
            hidden_states = language._deepstack_process(
                hidden_states, visual_pos_masks, deepstack_visual_embeds[idx])
            residual = None
    norm_result = language.norm(hidden_states, residual)
    hidden_states = norm_result[0] if isinstance(norm_result, tuple) else norm_result
    if sequence_keep is not None:
        # ModelAgent/scheduler retain their original sequence lengths. Only
        # the retained final prompt token is used for next-token generation.
        restored = hidden_states.new_zeros(original_shape)
        restored.index_copy_(1, sequence_keep, hidden_states)
        hidden_states = restored
    return hidden_states
