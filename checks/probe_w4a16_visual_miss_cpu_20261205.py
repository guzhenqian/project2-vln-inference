"""CPU structural and byte-order checks for the nine-image compact transfer path."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from navigation_stage2_common import ROOT, digest, write
import navigation_w4a16_visual_miss_20261205 as visual


class TestCache(dict):
    evictions=0
    counters={'h2d_feature_bytes':0,'d2h_feature_bytes':0}

    def snapshot(self):
        return self.counters.copy()

    def lookup(self,keys):
        return {k:self[k] for k in keys if k in self}

    def put(self,key,features):
        self[key]=features

    def touch_slots(self,keys):
        assert all(k in self for k in keys)


def verify():
    import torch
    from lmdeploy.pytorch.model_inputs import VisionModelInputs
    from lmdeploy.pytorch.multimodal.data_type import MultiModalTensor
    from lmdeploy.pytorch.models.qwen3_vl import Qwen3VLForConditionalGeneration
    torch.set_num_threads(2)
    assert visual.install('cpu') and not torch.cuda.is_initialized()
    ids=[dict(rgb_bytes=640*480*3,rgb_sha256=str(i),native_grid=list(visual.GRID)) for i in range(9)]
    frame=torch.linspace(-1,1,1536)[None,:].expand(1200,-1)
    slots=tuple(frame+i for i in range(9))
    images=[MultiModalTensor(data=t,start=j*300,end=(j+1)*300,meta={
        'grid_thw':torch.tensor([visual.GRID]),'image_token_id':7,visual.strict.IDENTITY_KEY:ids[j]})
        for j,t in enumerate(slots)]
    visual._READY=True
    moved=VisionModelInputs(input_multimodals=[{'image':images}]).to_device('cuda')
    actual=moved.input_multimodals[0]['image']
    assert all(a.data is b.data and a.meta[visual.CPU_SLOT] is b.data and a.meta[visual.DEFERRED]
               for a,b in zip(actual,images,strict=True))
    row=torch.arange(1200,dtype=torch.float16).reshape(1200,1)
    pos=row.repeat(9,1)
    cu=torch.arange(1200,10801,1200,dtype=torch.int32)
    marker=torch.empty(0,1536,dtype=torch.float16)
    grids=[list(visual.GRID)]*9
    geom=visual._native_positions(dict(grid_thw=torch.tensor(grids),vis_cu_seqlens=cu,
        vis_pos_emb=(pos.float(),pos.float()),pos_embeds=pos,pixel_values=marker))
    context=SimpleNamespace(input_multimodals=moved.input_multimodals,input_ids=torch.tensor([[1,7,9]]),
        input_embeddings=None,position_ids=None,attn_metadata=None,mrope_position_ids=None)
    model=SimpleNamespace(_fix_index=4,_w16_miss_geometry=geom)
    result=Qwen3VLForConditionalGeneration.prepare_inputs_for_generation(model,None,context=context)
    assert result['pixel_values'].numel()==0 and result[visual.strict.PRIVATE_KWARG]==ids
    cache=TestCache()
    state=SimpleNamespace(model=model,numeric_passed={0,1},tiered_copy_passed=True,identity={'fixture':True},lru=cache)

    def encode(patches,cu_seqlens,rotary_pos_emb,pos_embeds):
        assert patches.shape[0]==len(cu_seqlens)*1200==pos_embeds.shape[0]==rotary_pos_emb[0].shape[0]
        main=patches[::4,:4]+pos_embeds[::4]
        return main,[main+1,main+2,main+3]

    def compare(order):
        model._w16_miss_inputs=(tuple(slots[i] for i in order),True)
        reference=encode(torch.cat(model._w16_miss_inputs[0]).half(),cu,(pos,pos),pos)
        candidate,receipt=visual.cached_visual(encode,state,grids,[ids[i] for i in order],marker,cu,(pos,pos),pos)
        assert all(torch.equal(a.view(torch.uint8),b.view(torch.uint8)) for a,b in zip(
            visual.legacy.flatten_features(reference),visual.legacy.flatten_features(candidate),strict=True))
        return receipt

    order=list(range(9))
    keys=compare(order)['ordered_key_sha256']
    for permutation in (order,list(reversed(order)),[0,2,4,6,8,1,3,5,7]):
        for n in range(10):
            for i in permutation[:n]:
                del cache[keys[i]]
            record=compare(order)['compact_pixels']
            assert record['gpu_slots']==n and record['actual_h2d_patch_bytes']==n*1200*1536*4
    cache.clear()
    assert compare([0,1,1,2,3,2,3,2,3])['compact_pixels']['gpu_slots']==4
    assert not torch.cuda.is_initialized()
    return dict(status='passed',cuda_initialized=False,real_lmdeploy_hooks_installed=True,
        masks=30,features_per_comparison=4,duplicate_slots_tested=True,transfer_and_prepare_wrappers_exercised=True,
        fixture='CPU synthetic patch, position and feature arithmetic. GPU numeric and navigation gates are separate.',
        tested_sha256=digest(Path(visual.__file__)),self_sha256=digest(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output=parser.parse_args().output.resolve()
    assert output.is_relative_to(ROOT/'logs/navigation_w4a16_latency_20261205') and not output.exists()
    outcome=verify()
    output.parent.mkdir(exist_ok=True,parents=True)
    write(output,outcome)
    print(outcome)
