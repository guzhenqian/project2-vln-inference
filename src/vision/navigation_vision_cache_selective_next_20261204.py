"""Keep native-9 output bytes while padding only the affected visual output projections."""
from contextvars import ContextVar
from functools import wraps
from types import MethodType

import navigation_vision_cache_strict_20261204 as strict
import navigation_vision_cache_strict_padding_20261204 as helper


# Observed local shape classes in a native-9 diagnostic with identical input activations.
# Token count, image slots and the feature-equivalence gates remain independent of this choice.
BLOCK_TARGET = (0,3,3,3,6,6,6,8,8,9)
MERGER_TARGET = (0,1,4,4,4,5,6,7,8,9)
_PHYSICAL = ContextVar('w4a8_selective_visual_call', default=None)
_NATIVE_CONTRACT = strict.contract
_CACHE_IMPL = helper.cached_visual
_INSTALL_STRICT = strict._install_visual
_INSTALLED = False


def contract(mode):
    out = _NATIVE_CONTRACT(mode)
    out.update(schema='navigation_vision_selective_next_20261204/v1',
               padding_buckets=list(range(1,10)),
               padding='Only genuine missing images enter the visual encoder. Extra temporary rows are local '
                       'to MLP output and merger output projections; sliced before the following operation.',
               block_mlp_fc2_rows_in_images=list(BLOCK_TARGET[1:]),
               merger_fc2_rows_in_images=list(MERGER_TARGET[1:]),
               reference='Frozen native full-nine FP16 features. All four feature tensors must match bitwise.')
    return out


def install_projection(module, family, rows_per_image, targets):
    original = module.forward

    @wraps(original)
    def forward(self, x, *args, **kwargs):
        active = _PHYSICAL.get()
        if active is None:
            return original(x,*args,**kwargs)
        import torch
        count, evidence = active
        target = targets[count]
        assert x.ndim == 2 and x.shape[0] == count*rows_per_image
        evidence[family] += 1
        if count == target:
            return original(x,*args,**kwargs)
        n = x.shape[0]
        extra = (target-count)*rows_per_image
        copies, tail = divmod(extra,n)
        pieces = [x]*(copies+1)
        if tail:
            pieces.append(x[:tail])
        padded = torch.cat(pieces,dim=0)
        assert padded.shape[0] == target*rows_per_image
        return original(padded,*args,**kwargs)[:n]

    module.forward = MethodType(forward,module)


def attach(model, state):
    core = model.visual
    for block in core.blocks:
        install_projection(block.mlp.linear_fc2,'block_fc2_calls',1200,BLOCK_TARGET)
    for merger in [core.merger,*core.deepstack_merger_list]:
        install_projection(merger.linear_fc2,'merger_fc2_calls',300,MERGER_TARGET)
    assert len(core.deepstack_merger_list)==3 and len(core.blocks)==24
    _INSTALL_STRICT(model,state)


def cached_visual(native, state, grids, identities, pixels, cu, rotary, positions):
    eligible = helper.cache_eligible(grids)
    events = []

    def reduced(pixels, cu_seqlens, rotary_pos_emb, pos_embeds):
        if not eligible or cu_seqlens.numel()==9:
            return native(pixels,cu_seqlens=cu_seqlens,rotary_pos_emb=rotary_pos_emb,pos_embeds=pos_embeds)
        count = cu_seqlens.numel()
        assert 1 <= count < 9 and pixels.shape[0] == count*1200
        event = dict(genuine_missing_images=count,block_fc2_image_equivalents=BLOCK_TARGET[count],
                     merger_fc2_image_equivalents=MERGER_TARGET[count],block_fc2_calls=0,merger_fc2_calls=0)
        token = _PHYSICAL.set((count,event))
        try:
            output = native(pixels,cu_seqlens=cu_seqlens,rotary_pos_emb=rotary_pos_emb,pos_embeds=pos_embeds)
        finally:
            _PHYSICAL.reset(token)
        assert event['block_fc2_calls']==24 and event['merger_fc2_calls']==4
        events.append(event)
        return output

    output,stats = _CACHE_IMPL(reduced,state,grids,identities,pixels,cu,rotary,positions)
    stats['selective_output_projection_work'] = events
    stats['assembly'] = ('selective_output_projection_padding' if events else stats['assembly'])
    return output,stats


def install(mode):
    global _INSTALLED
    if not _INSTALLED:
        # All mutations are process-local to this experimental service. This keeps
        # the tested legacy controller's exact byte comparators and LRU untouched.
        helper.PAD_BUCKETS = tuple(range(1,10))
        strict.PAD_BUCKETS = helper.PAD_BUCKETS
        strict.contract = contract
        strict.cached_visual = cached_visual
        strict._install_visual = attach
        _INSTALLED = True
    return strict.install(mode)
