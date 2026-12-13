"""Reuse only native decoded JPEGs and native CPU preprocessor outputs from this navigation case."""
from collections import OrderedDict
from copy import deepcopy
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path


CAPACITY = 64
CPU_PIXEL_BYTES = 480 * 2**20
IMAGE_TAG = '_w4a8_trusted_jpeg_20261204'
CODE_HASHES = {
    'lmdeploy/serve/vl_async_engine.py':'ec2df78e5808558e4a22082d01445b6a81f3ac27fed0b304f24e5e84c79761c8',
    'lmdeploy/vl/utils.py':'01763862db1b9cdcc38f207fa54168c08fbff302573900acebbd5d1e8d25f15a',
}


def contract():
    return dict(schema='w4a8_case_local_native_jpeg_and_preprocess/v1',slots=CAPACITY,
                max_preprocess_bytes=CPU_PIXEL_BYTES,input='Exact complete data:image/jpeg;base64 URI SHA-256 computed by the server',
                cache_identity='case, original JPEG bytes, native processor configuration and per-image options',
                decoded='native PIL RGB from native GPU-service loader, cache only 640x480',
                tensors='private native CPU tensors copied on handoff, no placeholder or projected pixels',
                validate='all prepared fields, every warmup slot vs independent native decoding and native full preprocessing')


class Bounded:
    def __init__(self,limit):
        self.limit=limit
        self.items=OrderedDict()
        self.nbytes=0

    def clear(self):
        self.items.clear()
        self.nbytes=0

    def get(self,key):
        if key not in self.items:
            return None
        self.items.move_to_end(key)
        return self.items[key][0]

    def put(self,key,value,size):
        if size>self.limit or key in self.items:
            return
        self.items[key]=value,size
        self.nbytes+=size
        while len(self.items)>CAPACITY or self.nbytes>self.limit:
            self.nbytes-=self.items.popitem(last=False)[1][1]


def install(directory):
    import torch
    from lmdeploy.serve.vl_async_engine import VLAsyncEngine
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    from lmdeploy.vl import utils
    from transformers.feature_extraction_utils import BatchFeature
    import navigation_vision_cache_strict_20261204 as strict

    directory=Path(directory)
    assert json.loads((directory/'launch.json').read_bytes())['jpeg_preprocess_contract']==contract()
    root=Path(utils.__file__).resolve().parents[2]
    assert all(sha256((root/name).read_bytes()).hexdigest()==h for name,h in CODE_HASHES.items())
    native_convert=VLAsyncEngine.async_convert_to_pil_images.__func__
    native_preprocess=Qwen3VLModel.preprocess
    assert Path(native_preprocess.__code__.co_filename).resolve()==Path(strict.__file__).resolve()
    rgb=Bounded(CAPACITY*640*480*4)
    prepared=Bounded(CPU_PIXEL_BYTES)
    epoch=None
    index=0
    warm_gates=set()
    current=None

    def duplicate(item):
        return BatchFeature(data={key:value.clone() if isinstance(value,torch.Tensor) else deepcopy(value)
                                  for key,value in item.items()})

    def same(a,b):
        if a.keys()!=b.keys():
            return False
        for key,x in a.items():
            y=b[key]
            if isinstance(x,torch.Tensor):
                if x.device.type!='cpu' or y.device.type!='cpu' or x.dtype!=y.dtype or x.shape!=y.shape:
                    return False
                if not torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)):
                    return False
            elif x!=y:
                return False
        return True

    @classmethod
    @wraps(native_convert)
    async def convert(cls,messages):
        nonlocal epoch,current
        if isinstance(messages,dict):
            messages=[messages]
        positions=[]
        for mi,m in enumerate(messages):
            if m['role']!='user' or not isinstance(m['content'],list):
                continue
            for j,part in enumerate(m['content']):
                if part['type']=='text':
                    continue
                if part['type']!='image_url' or not part['image_url']['url'].startswith('data:image/jpeg;base64,'):
                    current=None
                    return await native_convert(cls,messages)
                positions.append((mi,j,part['image_url']))
        if not positions:
            current=None
            return await native_convert(cls,messages)
        assert current is None, 'Single active navigation request required'
        control=directory/'vision_cache_epoch.json'
        new_epoch=json.loads(control.read_bytes())['epoch'] if control.exists() else 'excluded_warmups'
        if new_epoch!=epoch:
            rgb.clear()
            prepared.clear()
            epoch=new_epoch
        if index>=2:
            assert warm_gates=={0,1}
        # Only copy dictionaries and short lists. The received JSON and original text
        # stay intact so the native full-route control can run on exactly the same bytes.
        changed=[dict(m,content=list(m['content'])) if isinstance(m['content'],list) else m for m in messages]
        keys=[]
        for mi,j,data in positions:
            key=sha256(data['url'].encode('ascii')).digest()
            decoded=rgb.get(key)
            keys.append((key,decoded is not None))
            if decoded is not None:
                changed[mi]['content'][j]=dict(type='image_data',image_data=dict(
                    {k:v for k,v in data.items() if k!='url'},data=decoded))
        result=await native_convert(cls,changed)
        for (mi,j,_),(key,hit) in zip(positions,keys):
            image=result[mi]['content'][j]['image']
            if image.mode!='RGB' or image.size!=(640,480):
                continue
            if not hit:
                rgb.put(key,image.copy(),image.width*image.height*4)
            setattr(image,IMAGE_TAG,key)
        # The two non-measured gates recompute every decoded image independently.
        reference=await native_convert(cls,messages) if index in (0,1) else None
        if reference is not None:
            for mi,j,_ in positions:
                a,b=result[mi]['content'][j]['image'],reference[mi]['content'][j]['image']
                assert a.size==b.size and a.mode==b.mode and a.tobytes()==b.tobytes()
        current=dict(index=index,epoch=epoch,decoded_hits=sum(hit for _,hit in keys),
                     slots=len(keys),decoded_cache_bytes=rgb.nbytes,reference=reference)
        return result

    @wraps(native_preprocess)
    def preprocess(self,messages,mm_processor_kwargs=None):
        nonlocal current,index
        if current is None:
            return native_preprocess(self,messages,mm_processor_kwargs)
        receipt=current
        try:
            images=self.collect_images(messages)
            assert len(images)==receipt['slots']
            processor=self.processor.image_processor
            namespace=sha256(strict.canonical(dict(processor=processor.to_dict(),
                effective_size=self.get_processor_args(mm_processor_kwargs),kwargs=mm_processor_kwargs,
                image_token_id=self.image_token_id))).digest()
            output=[]
            hits=0
            for image,opts in images:
                data_key=getattr(image,IMAGE_TAG,None)
                key=(namespace,data_key,strict.canonical(opts))
                item=prepared.get(key) if data_key is not None else None
                if item is None:
                    one=[dict(role='user',content=[dict(opts,type='image',image=image)])]
                    item=native_preprocess(self,one,mm_processor_kwargs)[-1]['content'][0]
                    if data_key is not None:
                        size=sum(v.numel()*v.element_size() for v in item.values() if isinstance(v,torch.Tensor))
                        prepared.put(key,duplicate(item),size)
                    output.append(item)
                else:
                    hits+=1
                    output.append(duplicate(item))
            reference=receipt.pop('reference')
            if reference is not None:
                native_outputs=native_preprocess(self,reference,mm_processor_kwargs)[-1]['content']
                assert len(output)==len(native_outputs) and all(same(a,b) for a,b in zip(output,native_outputs))
                for (image,opts),original in zip(images,native_outputs):
                    t=getattr(image,IMAGE_TAG,None)
                    if t is not None:
                        cached=prepared.get((namespace,t,strict.canonical(opts)))
                        assert cached is not None and same(duplicate(cached),original)
                warm_gates.add(index)
            receipt.update(prepared_hits=hits,prepared_bytes=prepared.nbytes,prepared_slots=len(prepared.items),
                           independent_native_bitwise_check=reference is not None)
            with (directory/f'jpeg_preprocess_{index:04d}.json').open('x',encoding='utf-8') as f:
                json.dump(receipt,f,ensure_ascii=False)
            messages.append(dict(role='preprocess',content=output))
            return messages
        finally:
            current=None
            index+=1

    VLAsyncEngine.async_convert_to_pil_images=convert
    Qwen3VLModel.preprocess=preprocess
