"""Transfer only genuine image misses and reuse native nine-image visual positions."""
from collections import Counter
from dataclasses import replace
from functools import wraps
from pathlib import Path

import navigation_latency_vision_cpu_cache_v2_20261120 as legacy
import navigation_vision_cache_selective_next_20261204 as selective
import navigation_vision_cache_strict_20261204 as strict
import navigation_vision_selective_gpu64_20261204 as gpu64
import navigation_vision_tiered_helper_20261204 as tier
from navigation_stage2_common import ROOT, digest, read


contract = gpu64.contract
GRID=(1,30,40)
CPU_SLOT='_w4a16_visual_cpu_slot'
DEFERRED='_w4a16_visual_deferred'
_READY=False
_INSTALLED=False


def miss_contract():
    return dict(schema='w4a16_visual_miss/v1',eligible='nine 1x30x40 images with trusted strict RGB identity',
        pixels='During formal nine-image requests, original CPU FP32 patches are moved and converted on GPU only for distinct feature misses.',
        positions='Original native nine-image position tensors from excluded warmup; all nine slices must match bitwise for each position array.',
        fallback='Other input batches use native transfer and preparation.',visual_storage='gpu_hot64_cpu_cold',
        quality='Two original full-input hashes, four native feature tensors across 25 miss masks, and original GPU64 transfer gates.')


def _eligible(images):
    return len(images)==9 and all(
        strict.IDENTITY_KEY in (i.meta or {}) and tuple(i.meta[strict.IDENTITY_KEY]['native_grid'])==GRID
        and tuple(i.data.shape)==(1200,1536) and i.data.device.type=='cpu'
        and str(i.data.dtype)=='torch.float32' for i in images)


def _native_positions(raw):
    import torch
    grid=raw['grid_thw']
    assert grid.tolist()==[list(GRID)]*9
    cu=raw['vis_cu_seqlens']
    assert cu.tolist()==[1200*i for i in range(1,10)]
    dtype=torch.float16
    rotary=tuple(t.to(dtype) for t in raw['vis_pos_emb'])
    pos=raw['pos_embeds']
    for array in (*rotary,pos):
        assert array.shape[0]==10800
        each=array.detach().contiguous().view(torch.uint8).reshape(9,-1)
        assert torch.equal(each,each[:1].expand_as(each)), 'Nine-image visual geometry differs between slots'
    return dict(grid=grid,cu=cu,rotary=rotary,pos=pos,
                marker=raw['pixel_values'].new_empty((0,1536),dtype=dtype))


def install(mode):
    global _INSTALLED
    if _INSTALLED:
        return True
    import torch
    import lmdeploy.pytorch.model_inputs as engine_inputs
    import lmdeploy.pytorch.multimodal.data_type as multimodal_types
    from lmdeploy.pytorch.model_inputs import VisionModelInputs
    from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLForConditionalGeneration
    assert digest(Path(engine_inputs.__file__))=='7bbbb91cd2a4497a95b3751003d5c4d03ece99d35f148acb7bfd71e6c0fa8adf'
    assert digest(Path(multimodal_types.__file__))=='5d59a944fed0d9998e519fb3d12a06b9d245149d60228c148a43fd16a185e1ad'
    assert gpu64.install(mode)
    original_move=VisionModelInputs.to_device
    original_prepare=Qwen3VLForConditionalGeneration.prepare_inputs_for_generation

    @wraps(original_move)
    def move(self,device,non_blocking=False):
        batches=self.input_multimodals
        if (torch.device(device).type!='cuda' or not batches or len(batches)!=1 or
                set(batches[0])!={'image'} or not _eligible(batches[0]['image'])):
            return original_move(self,device,non_blocking)
        images=batches[0]['image']
        if _READY:
            # Preserve the CPU patch tensor until the visual LRU has been queried.
            # Native position construction uses the original grid, start and end.
            out=original_move(replace(self,input_multimodals=None),device,non_blocking)
            out.input_multimodals=[{'image':[replace(i,meta={**i.meta,DEFERRED:True,CPU_SLOT:i.data}) for i in images]}]
        else:
            out=original_move(self,device,non_blocking)
            for src,dst in zip(images,out.input_multimodals[0]['image'],strict=True):
                dst.meta[CPU_SLOT]=src.data
        return out

    @wraps(original_prepare)
    def prepare(self,past_key_values,inputs_embeds=None,context=None):
        batches=context.input_multimodals
        images=batches[0].get('image',[]) if batches and len(batches)==1 and batches[0] else []
        active=len(images)==9 and all(CPU_SLOT in i.meta for i in images)
        if not active:
            self._w16_miss_inputs=None
            return original_prepare(self,past_key_values,inputs_embeds,context)
        deferred=all(i.meta.get(DEFERRED,False) for i in images)
        self._w16_miss_inputs=(tuple(i.meta[CPU_SLOT] for i in images),deferred)
        if not deferred:
            raw=original_prepare(self,past_key_values,inputs_embeds,context)
            self._w16_miss_geometry=_native_positions(raw)
            return raw
        assert _READY and inputs_embeds is None and not context.input_embeddings
        geom=self._w16_miss_geometry
        ids=context.input_ids
        assert ids.device==geom['marker'].device
        token_id=images[0].meta['image_token_id']
        assert all(i.meta['image_token_id']==token_id for i in images)
        return dict(input_ids=ids,position_ids=context.position_ids,past_key_values=past_key_values,
            attn_metadata=context.attn_metadata,inputs_embeds=None,mrope_position_ids=context.mrope_position_ids,
            pixel_values=geom['marker'],vis_cu_seqlens=geom['cu'],vis_pos_emb=geom['rotary'],
            image_mask=ids==token_id,grid_thw=geom['grid'],pos_embeds=geom['pos'],
            **{strict.PRIVATE_KWARG:[i.meta[strict.IDENTITY_KEY] for i in images]})

    VisionModelInputs.to_device=move
    Qwen3VLForConditionalGeneration.prepare_inputs_for_generation=prepare
    selective._CACHE_IMPL=cached_visual
    _INSTALLED=True
    return True


def cached_visual(native,state,grids,identities,pixels,cu,rotary,positions):
    global _READY
    import torch
    if not tier.cache_eligible(grids):
        return tier.cached_visual(native,state,grids,identities,pixels,cu,rotary,positions)
    slots,deferred=state.model._w16_miss_inputs
    assert len(slots)==len(grids)==len(identities)==9 and pixels.dtype==torch.float16
    geom=state.model._w16_miss_geometry
    formal=state.model._fix_index>=2
    assert deferred==formal
    if formal:
        assert pixels.numel()==0 and state.numeric_passed=={0,1} and state.tiered_copy_passed
    keys=[legacy.sha(legacy.canonical(dict(input=i,grid=g,target_dtype=str(pixels.dtype),model=state.identity)))
          for g,i in zip(grids,identities)]
    first={}
    for j,k in enumerate(keys):
        first.setdefault(k,j)
    previous=state.lru.snapshot()
    previous_evictions=state.lru.evictions
    hits=state.lru.lookup(keys)
    values=dict(hits)
    missing=[k for k in first if k not in hits]
    size=len(missing)
    native_full=None
    if missing:
        # Preserve the original copy-then-cast order. A narrowing transfer on
        # CPU could select a different rounding implementation.
        extent=1200*size
        packed=slots[0].new_empty((extent,1536),device=pixels.device)
        for j,k in enumerate(missing):
            packed.narrow(0,1200*j,1200).copy_(slots[first[k]],non_blocking=True)
        patches=packed.to(dtype=pixels.dtype)
        enc=native(patches,cu_seqlens=geom['cu'][:size],rotary_pos_emb=tuple(r[:extent] for r in geom['rotary']),
                   pos_embeds=geom['pos'][:extent])
        arrays=[t.split(300,dim=0) for t in legacy.flatten_features(enc)]
        if size==9:
            native_full=enc
        if state.model._fix_index==1 and not state.tiered_copy_passed:
            assert size==9
            tier._copy_gate(state,arrays)
        for j,k in enumerate(missing):
            features=tuple(t[j] for t in arrays)
            values[k]=features
            state.lru.put(k,features)
    state.lru.touch_slots(keys)
    if native_full is not None:
        output=native_full
    else:
        assembled=[torch.cat([values[k][j] for k in keys]) for j in range(4)]
        output=(assembled[0],assembled[1:])
    after=state.lru.snapshot()
    delta={k:after[k]-previous[k] for k in state.lru.counters}
    if state.model._fix_index==1:
        # All pre-forward numerical gates run synchronously. State.begin()
        # additionally requires both smoke gates before any formal use.
        _READY=True
    return output,dict(image_slots=9,distinct_images=len(first),ordered_key_sha256=keys,grids=grids,
        historical_hit_slots=sum(k in hits for k in keys),historical_hit_distinct=len(hits),
        within_request_duplicate_slots=9-len(first),within_request_deduplicated_miss_slots=sum(k not in hits for k in keys)-size,
        encoded_distinct_misses=size,native_encoded_image_slots=size,padding_image_slots=0,native_vision_forward_calls=int(size>0),
        h2d_feature_bytes=delta['h2d_feature_bytes'],d2h_feature_bytes=delta['d2h_feature_bytes'],
        evictions=state.lru.evictions-previous_evictions,cache_eligible=True,assembly='gpu_feature_cache_and_compact_native_pixels',
        tiered_cache=dict(storage='gpu_hot64_cpu_cold',delta=delta,after=after,gpu_hot_capacity=64,total_capacity=200,
                          individual_owned_image_storage=True),
        rgb_identity_bytes=sum(i['rgb_bytes'] for i in identities),output_features=legacy.describe_features(output),
        compact_pixels=dict(full_native_input_deferred=deferred,geometry_reused=formal,host_slots=len(slots),gpu_slots=size,
                            actual_h2d_patch_bytes=sum(slots[first[k]].numel()*slots[first[k]].element_size() for k in missing)))


def audit_visual_miss(directory,raw):
    service=Path(directory)/'service'
    assert read(service/'launch.json')['visual_miss_contract']==miss_contract()
    numeric=read(service/'vision_cache_numeric_0001.json')
    assert numeric['passed'] and len(numeric['partial_hit_gates'])==25
    for gate in numeric['partial_hit_gates']:
        p=gate['execution']['compact_pixels']
        assert gate['strict_passed'] and p['gpu_slots']==gate['distinct_misses']
    totals=Counter()
    evidence=[]
    for i in range(4,raw['timing_end_exclusive']):
        file=service/f'vision_cache_request_{i:04d}.json'
        r=read(file)
        if not r['cache_eligible']:
            assert 'compact_pixels' not in r
            continue
        p=r['compact_pixels']
        assert p['full_native_input_deferred'] and p['geometry_reused']
        assert p['host_slots']==9 and p['gpu_slots']==r['encoded_distinct_misses']==r['native_encoded_image_slots']
        assert p['actual_h2d_patch_bytes']==p['gpu_slots']*1200*1536*4
        totals.update(nine_image_requests=1,host_slots=9,uploaded_gpu_slots=p['gpu_slots'],
                      uploaded_bytes=p['actual_h2d_patch_bytes'],avoided_bytes=(9-p['gpu_slots'])*1200*1536*4)
        evidence.append(dict(path=file.relative_to(ROOT).as_posix(),sha256=digest(file)))
    assert totals['nine_image_requests'] and totals['avoided_bytes']
    return dict(totals=dict(totals),receipts=evidence)
