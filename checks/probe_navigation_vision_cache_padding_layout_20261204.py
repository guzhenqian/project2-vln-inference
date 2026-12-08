"""CPU tensor layout checks with a fake encoder; no real feature/speed claim."""
import json
from types import SimpleNamespace
import torch
import navigation_latency_vision_cpu_cache_v2_20261120 as legacy
from navigation_vision_cache_padding_20261204 import cached_visual, padding_plan


def main():
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    grids = [[1,30,40]]*9
    pixels = torch.cat([torch.full((1200,1),i,dtype=torch.float16) for i in range(9)])
    positions = pixels+30
    rotary = (pixels+10,pixels+20)
    cu = torch.arange(1200,10801,1200,dtype=torch.int32)
    identities = [dict(rgb_sha256=str(i),rgb_bytes=921600) for i in range(9)]
    calls = []

    def encoder(values,cu_seqlens,rotary_pos_emb,pos_embeds):
        n = values.shape[0]//1200
        assert torch.equal(cu_seqlens,torch.arange(1200,n*1200+1,1200,dtype=torch.int32))
        assert torch.equal(rotary_pos_emb[0],values+10)
        assert torch.equal(rotary_pos_emb[1],values+20)
        assert torch.equal(pos_embeds,values+30)
        labels = values.reshape(n,1200,1)[:,0,0].tolist()
        calls.append(labels)
        result = torch.cat([torch.full((300,2),v,dtype=torch.float16) for v in labels])
        return result,[result+100,result+200,result+300]

    state = SimpleNamespace(lru=legacy.CpuLRU(200),identity=dict(fixture='CPU fake encoder'))
    expected = encoder(pixels,cu,rotary,positions)

    def operation():
        output,stats = cached_visual(encoder,state,grids,identities,pixels,cu,rotary,positions)
        assert all(torch.equal(a,b) for a,b in zip(legacy.flatten_features(output),legacy.flatten_features(expected)))
        return stats

    cold = operation()
    assert cold['native_encoded_image_slots'] == 9
    count = len(calls)
    hit = operation()
    assert len(calls) == count and hit['encoded_distinct_misses'] == 0
    keys = cold['ordered_key_sha256']
    tests = []
    for label,order in [('prefix',list(range(9))),('suffix',list(reversed(range(9)))),('even_odd',[0,2,4,6,8,1,3,5,7])]:
        for missing in range(1,9):
            mask = order[:missing]
            state.lru.discard_for_numeric_gate([keys[i] for i in mask])
            stats = operation()
            real_indices = sorted(mask)
            assert calls[-1] == padding_plan(real_indices)
            assert stats['encoded_distinct_misses'] == missing
            assert stats['native_encoded_image_slots'] == len(padding_plan(real_indices))
            assert stats['historical_hit_distinct'] == 9-missing
            tests.append(dict(mask=label,missing=missing,padded=stats['native_encoded_image_slots']))
    before = (list(state.lru.entries),state.lru.bytes)
    small_pixels = torch.cat([pixels[:1200],pixels[:1200]])
    output,stats = cached_visual(encoder,state,grids[:2],[identities[0]]*2,small_pixels,
        torch.tensor([1200,2400],dtype=torch.int32),(small_pixels+10,small_pixels+20),small_pixels+30)
    assert calls[-1] == [0,0] and not stats['cache_eligible']
    assert (list(state.lru.entries),state.lru.bytes) == before
    assert all(torch.equal(t[:300],t[300:]) for t in legacy.flatten_features(output))
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True,device='cpu',cuda_initialized=False,
        scope='Fake encoder layout/slot/rotary/cu/copy/bypass checks, not numerical GPU evidence',
        masks=tests,small_batch_cache_unmodified=True,all_four_feature_arrays_checked=True),indent=2))


if __name__ == '__main__':
    main()
