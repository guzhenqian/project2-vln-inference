"""CPU-only tier ownership/eviction accounting with fake tensors, no model imports."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from navigation_vision_tiered_lru_20261204 import TieredLRU, IMAGE_BYTES


class Device:
    def __init__(self,kind): self.type=kind
    def __eq__(self,other): return isinstance(other,Device) and self.type==other.type


GPU,CPU=Device('cuda'),Device('cpu')


class Feature:
    shape=(300,2560)
    dtype='torch.float16'
    def __init__(self,tag,device=GPU): self.tag,self.device=tag,device
    def detach(self): return self


class Storage:
    shape=(4,300,2560)
    def __init__(self,tags,device=GPU): self.tags,self.device=list(tags),device
    def is_contiguous(self): return True
    def numel(self): return 4*300*2560
    def element_size(self): return 2
    def untyped_storage(self): return SimpleNamespace(nbytes=lambda:IMAGE_BYTES)
    def to(self,device,non_blocking=False):
        assert not non_blocking
        return Storage(self.tags,CPU if device=='cpu' else device)
    def unbind(self,dim):
        assert dim==0
        return tuple(Feature(tag,self.device) for tag in self.tags)


def main():
    assert not any(name in sys.modules for name in ('torch','lmdeploy','triton'))
    fake=SimpleNamespace(stack=lambda tensors,dim:Storage([t.tag for t in tensors]))
    sys.modules['torch']=fake
    try:
        cache=TieredLRU(8,2)
        for index in range(8):
            key=str(index);assert cache.lookup([key])=={}
            features=tuple(Feature(index*10+j) for j in range(4))
            cache.put(key,features);features[0].tag=-1000
            cache.touch_slots([key])
            assert cache.entries[key].tags==[index*10+j for j in range(4)]
        assert len(cache.hot)==2 and cache.gpu_bytes==2*IMAGE_BYTES
        assert cache.cpu_bytes==6*IMAGE_BYTES and cache.counters['demotions']==6
        hits=cache.lookup(['0','7'])
        assert [t.tag for t in hits['0']]==[0,1,2,3]
        assert [t.tag for t in hits['7']]==[70,71,72,73]
        assert cache.counters['promotions']==1 and cache.counters['h2d_feature_bytes']==IMAGE_BYTES
        cache.touch_slots(['0','7']);del hits
        cache.lookup(['8']);cache.put('8',tuple(Feature(80+j) for j in range(4)));cache.touch_slots(['8'])
        assert len(cache.entries)==8 and cache.evictions==1 and '1' not in cache.entries
        assert '0' in cache.entries and '7' in cache.entries
        cache.discard_for_numeric_gate(['0','7']);assert len(cache.entries)==6
        before=cache.clear();assert before==dict(entries=6,bytes=6*IMAGE_BYTES)
        assert not cache.entries and not cache.hot and cache.cpu_bytes==cache.gpu_bytes==cache.bytes==0
        assert cache.lookup(['new'])=={}
        cache.put('new',tuple(Feature(100+j) for j in range(4)));cache.touch_slots(['new'])
        assert cache.gpu_bytes==IMAGE_BYTES and cache.cpu_bytes==0
        try: cache.lookup(['a','b','c'])
        except AssertionError: pass
        else: raise AssertionError('Oversized protected request accepted')
    finally:
        del sys.modules['torch']
    root=Path(__file__).resolve().parents[1]
    names=('navigation_vision_tiered_lru_20261204.py','navigation_vision_tiered_helper_20261204.py',
           'navigation_vision_selective_gpu64_20261204.py',Path(__file__).name)
    for name in names: ast.parse((root/'checks'/name).read_text())
    assert not any(name in sys.modules for name in ('torch','lmdeploy','triton'))
    print(json.dumps(dict(passed=True,gpu_executed=False,real_tensor_packages_imported=False,
        scope='Fake-tensor CPU policy/ownership/accounting only; real four-feature bytes and CUDA transfer/layout gates remain required',
        checks=['owned image allocation survives caller mutation','GPU capacity bound and current-image protection',
                'CPU demotion and GPU promotion preserve all four feature identities','H2D/D2H/D2D logical accounting',
                'global200-style LRU eviction distinct from GPU eviction','numeric discard','epoch clear/reset','oversize protected set rejected'],
        fixed_gpu64_bytes=64*IMAGE_BYTES,fixed_gpu64_mib=64*IMAGE_BYTES/2**20,
        source_sha256={name:hashlib.sha256((root/'checks'/name).read_bytes()).hexdigest() for name in names}),indent=2))


if __name__=='__main__':main()
