"""Share one privately held, version-tracked CPU pixel storage among independent request wrappers."""
from copy import deepcopy
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path

from navigation_stage2_common import ROOT, digest


JPEG = 'checks/navigation_w4a8_jpeg_preprocess_next_20261204.py'
JPEG_SHA = '28ec3ed55edc3b91793cb458473a88622d5085239a05401f1883caa60861c834'
READER_SHA = {
    'lmdeploy/vl/model/base.py': '3fdc7a552b83449fa000247ab02ee8b1048f7e700799fdb1da96306e6801d9d1',
    'lmdeploy/vl/model/qwen3.py': '5b0369a27ae133b661309eee58cec1315b3a562d35cd6e4994b21b8d5ed91173',
    'lmdeploy/pytorch/models/qwen2_5_vl.py': 'b5dff117a94bef52686a883b4581befd2c0dfc429c4e4784a2ddd26ef93fef99',
    'lmdeploy/pytorch/models/qwen3_vl.py': '377b26921dfe42b7d91c2306a908713741fa461a792863b18da0182435127e25',
    'lmdeploy/pytorch/multimodal/data_type.py': '5d59a944fed0d9998e519fb3d12a06b9d245149d60228c148a43fd16a185e1ad',
}


def contract():
    return dict(schema='case_local_immutable_host_pixels/v1', pixel_dtype='float32', shape=[1200,1536],
                slot_storage='one newly prepared contiguous CPU pixel storage, independent version-tracked views',
                nonpixel_fields='separate dictionary and cloned small tensors; metadata deep-copied',
                guards='version and storage identity on every checkout and after each request; bytes before/after both warmups',
                inherited_jpeg_source=JPEG_SHA, checked_downstream_files=READER_SHA)


class SharedPixels:
    def __init__(self, pixels):
        import torch
        assert pixels.device.type == 'cpu' and pixels.dtype == torch.float32
        assert pixels.shape == (1200,1536) and pixels.is_contiguous() and pixels.storage_offset() == 0
        assert pixels.numel() * pixels.element_size() == pixels.untyped_storage().nbytes()
        # Inference tensors lack a version counter. Adopt their fresh storage into a
        # normal tensor, and issue all downstream views through that single owner.
        with torch.inference_mode(False):
            self.owner = torch.empty(0,dtype=pixels.dtype).set_(pixels.untyped_storage(), 0,
                                                              tuple(pixels.shape), tuple(pixels.stride()))
        self.version = self.owner._version
        self.address = self.owner.data_ptr()
        assert self.address == pixels.data_ptr()

    def check(self):
        assert self.owner._version == self.version and self.owner.data_ptr() == self.address, 'Shared CPU pixel buffer mutated'

    def view(self):
        import torch
        self.check()
        with torch.inference_mode(False):
            view = self.owner.view_as(self.owner)
        assert view.data_ptr() == self.address and view._version == self.version
        return view

    def checksum(self):
        return sha256(memoryview(self.owner.numpy()).cast('B')).hexdigest()


class Shares:
    def __init__(self):
        self.insertions = self.hits = 0
        self.pending = []

    def duplicate(self, item):
        import torch
        from transformers.feature_extraction_utils import BatchFeature
        storage = getattr(item, '_navigation_cpu_pixel_owner', None)
        if storage is None:
            storage = SharedPixels(item['pixel_values'])
            # The original item is handed out on a cold miss. Replace its reference
            # before handoff so mutations through that first view are visible too.
            item['pixel_values'] = storage.view()
            self.insertions += 1
        else:
            self.hits += 1
        wrapper = BatchFeature(data={k:(storage.view() if k == 'pixel_values' else
                                       v.clone() if isinstance(v,torch.Tensor) else deepcopy(v))
                                     for k,v in item.items()})
        object.__setattr__(wrapper, '_navigation_cpu_pixel_owner', storage)
        self.pending.append(storage)
        return wrapper

    def finish(self):
        for owner in self.pending:
            owner.check()
        entries = self.pending
        self.pending = []
        return entries


def install(directory):
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    import lmdeploy
    directory = Path(directory)
    assert digest(ROOT/JPEG) == JPEG_SHA
    assert json.loads((directory/'launch.json').read_bytes())['host_shared_contract'] == contract()
    site = Path(lmdeploy.__file__).resolve().parent.parent
    assert all(digest(site/p) == value for p,value in READER_SHA.items())
    previous = Qwen3VLModel.preprocess
    jpeg = previous
    while Path(jpeg.__code__.co_filename).resolve() != (ROOT/JPEG).resolve():
        jpeg = jpeg.__wrapped__
    cells = dict(zip(jpeg.__code__.co_freevars, jpeg.__closure__))
    assert cells['duplicate'].cell_contents.__name__ == 'duplicate'
    prepared = cells['prepared'].cell_contents
    shares = Shares()
    cells['duplicate'].cell_contents = shares.duplicate
    cleared = []
    original_clear = prepared.clear

    def clear():
        before = len(prepared.items)
        original_clear()
        assert not prepared.items and prepared.nbytes == 0
        cleared.append(before)

    prepared.clear = clear
    next_index = 0
    previous_warmup = []

    def write_once(path, value):
        with path.open('x') as file:
            json.dump(value,file)

    @wraps(previous)
    def preprocess(self, messages, mm_processor_kwargs=None):
        nonlocal next_index, previous_warmup
        if next_index:
            completed = shares.finish()
            for owner, expected in previous_warmup:
                assert owner.checksum() == expected, 'Warmup CPU storage changed after model handoff'
            write_once(directory/f'host_shared_verified_{next_index-1:04d}.json',
                       dict(index=next_index-1, checked_versions=len(completed), checked_warmup_bytes=len(previous_warmup)))
        before = (shares.insertions, shares.hits)
        result = previous(self, messages, mm_processor_kwargs)
        row = json.loads((directory/f'jpeg_preprocess_{next_index:04d}.json').read_bytes())
        ins, hits = shares.insertions-before[0], shares.hits-before[1]
        if next_index >= 2:
            assert hits == row['prepared_hits'] and ins + hits == row['slots']
        else:
            assert row['independent_native_bitwise_check']
        previous_warmup = [(owner,owner.checksum()) for owner in shares.pending] if next_index < 2 else []
        write_once(directory/f'host_shared_request_{next_index:04d}.json',dict(
            index=next_index, checked_epoch=row['epoch'], insertions=ins, hits=hits, slots=row['slots'],
            avoided_full_pixel_clones=ins+hits, checked_after_next_preprocess=True, reset_previous_entries=cleared[:]))
        cleared.clear()
        next_index += 1
        return result

    Qwen3VLModel.preprocess = preprocess


def audit_shared(directory, result):
    service = Path(directory)/'service'
    launch = json.loads((service/'launch.json').read_bytes())
    assert launch['host_shared_contract'] == contract()
    receipts=[]
    index=4
    for case in result['episodes']:
        for j in range(case['actual_model_calls']):
            p=service/f'host_shared_request_{index:04d}.json'
            q=service/f'host_shared_verified_{index:04d}.json'
            a,b=json.loads(p.read_bytes()),json.loads(q.read_bytes())
            assert a['index']==b['index']==index and b['checked_versions']==a['slots']>0
            assert a['avoided_full_pixel_clones']==a['slots']==a['hits']+a['insertions']
            assert len(a['reset_previous_entries'])==int(j==0)
            receipts.append(dict(index=index, request_sha256=digest(p), post_request_sha256=digest(q),
                                 avoided_full_pixel_clones=a['slots']))
            index+=1
    assert index==result['timing_end_exclusive']
    for i in (0,1):
        warm=json.loads((service/f'host_shared_verified_{i:04d}.json').read_bytes())
        assert warm['checked_versions']==warm['checked_warmup_bytes']>0
    return dict(contract=contract(),formal_request_receipts=receipts,avoided_full_pixel_clones=sum(
        r['avoided_full_pixel_clones'] for r in receipts))
