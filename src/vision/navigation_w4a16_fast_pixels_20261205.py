"""Exact CPU patch packing for the existing 640x480 RGB navigation inputs."""
import ctypes
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import time

from navigation_stage2_common import ROOT


SOURCE = 'checks/navigation_w4a16_rgb_patch_20261205.cpp'
LIBRARY = 'logs/navigation_w4a16_latency_20261205/cpu_pixel_v2/libpatch.so'
SOURCES = {
    'transformers/models/qwen2_vl/image_processing_qwen2_vl_fast.py':
        '09bfa9b17df7c3f0c6159bc34008ee50f21d2472cd5bae7e5c21ba1ca13a423c',
}
SIZE = {'shortest_edge':65536, 'longest_edge':16777216}


def contract():
    files = {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in (SOURCE,LIBRARY)}
    return dict(schema='w4a16_exact_rgb_patch/v1', files=files, checked_library_sources=SOURCES,
                geometry='RGB 640x480, patch 16, spatial merge 2, temporal repeat 2',
                normalizer='256 exact native FP32 lookup entries per channel',
                other_geometry='native processor', reference='native processor on natural warmups')


class RgbPatch:
    def __init__(self, native, processor, threads=4):
        import numpy as np
        import torch
        from PIL import Image
        self.fn = ctypes.CDLL(str(ROOT/LIBRARY)).pack_rgb_640x480
        self.fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self.threads=threads
        self.fn.restype = None
        self.grid = torch.tensor([[1,30,40]],dtype=torch.long)
        ramp = np.broadcast_to(np.arange(640,dtype=np.uint8)[None,:,None], (480,640,3)).copy()
        image = Image.fromarray(ramp)
        reference = native(processor,images=image,videos=None,size=SIZE,return_tensors='pt')
        pixels = reference['pixel_values']
        assert set(reference) == {'pixel_values','image_grid_thw'}
        assert pixels.device.type=='cpu' and pixels.dtype==torch.float32 and tuple(pixels.shape)==(1200,1536)
        assert torch.equal(reference['image_grid_thw'],self.grid)
        # Invert the native spatial patch permutation on one synthetic image.
        frame = pixels.reshape(15,20,2,2,3,2,16,16)[:,:,:,:,:,0]
        frame = frame.permute(0,2,5,1,3,6,4).reshape(480,640,3)
        self.lut = frame[0,:256].T.contiguous()
        assert self.lut.numel()==768
        self.assert_exact(reference,self.pack(image))

    def pack(self, image):
        import torch
        from transformers.feature_extraction_utils import BatchFeature
        assert image.mode=='RGB' and image.size==(640,480)
        rgb = image.tobytes()
        assert len(rgb)==640*480*3
        pixels = torch.empty((1200,1536),dtype=torch.float32,device='cpu')
        self.fn(rgb,self.lut.data_ptr(),pixels.data_ptr(),self.threads)
        return BatchFeature(data={'pixel_values':pixels,'image_grid_thw':self.grid.clone()})

    @staticmethod
    def assert_exact(reference, actual):
        import torch
        assert actual.keys()==reference.keys()
        for name,wanted in reference.items():
            got=actual[name]
            assert wanted.dtype==got.dtype and wanted.shape==got.shape
            assert torch.equal(wanted.contiguous().view(torch.uint8),got.contiguous().view(torch.uint8)),name


def supports_config(processor):
    return (processor.patch_size==16 and processor.temporal_patch_size==2 and processor.merge_size==2
            and processor.do_normalize and processor.do_rescale and processor.do_resize
            and processor.image_mean==[0.5]*3 and processor.image_std==[0.5]*3
            and processor.rescale_factor==1/255 and not processor.do_center_crop and not processor.do_pad)


def install(directory):
    import transformers
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
    directory=Path(directory)
    expected=contract()
    assert json.loads((directory/'launch.json').read_bytes())['fast_pixel_contract']==expected
    packages=Path(transformers.__file__).resolve().parents[1]
    assert all(sha256((packages/p).read_bytes()).hexdigest()==h for p,h in SOURCES.items())
    native=Qwen2VLImageProcessorFast.preprocess
    packer=None
    checks=0
    receipt=None
    request_index=0

    @wraps(native)
    def preprocess(self,images=None,videos=None,**kwargs):
        nonlocal packer,checks
        if not (isinstance(images,Image.Image) and images.mode=='RGB' and images.size==(640,480)
                and videos is None and kwargs=={'size':SIZE,'return_tensors':'pt'} and supports_config(self)):
            if receipt is not None:
                receipt['native_fallback']+=1
            return native(self,images=images,videos=videos,**kwargs)
        if packer is None:
            packer=RgbPatch(native,self)
        started=time.perf_counter()
        output=packer.pack(images)
        if receipt is not None:
            receipt['packed_images']+=1
            receipt['packing_ms']+=(time.perf_counter()-started)*1000
        # These are at startup. JPEG and vision gates also check the complete
        # two-image and nine-image natural inputs, including model input bytes.
        if checks<11:
            reference=native(self,images=images,videos=videos,**kwargs)
            packer.assert_exact(reference,output)
            checks+=1
            if checks==11:
                (directory/'fast_pixel_gate.json').write_text(json.dumps(dict(
                    exact=True, natural_native_comparisons=checks, config=expected)), encoding='utf-8')
        return output

    Qwen2VLImageProcessorFast.preprocess=preprocess

    jpeg_preprocess=Qwen3VLModel.preprocess

    @wraps(jpeg_preprocess)
    def measured(self,messages,mm_processor_kwargs=None):
        nonlocal receipt,request_index
        assert receipt is None
        receipt=dict(index=request_index,packed_images=0,native_fallback=0,packing_ms=0.)
        try:
            result=jpeg_preprocess(self,messages,mm_processor_kwargs)
            if request_index>=2:
                assert packer is not None and checks==11
            receipt['gates_seen']=checks
            with (directory/f'fast_pixel_request_{request_index:04d}.json').open('x',encoding='utf-8') as f:
                json.dump(receipt,f)
            request_index+=1
            return result
        finally:
            receipt=None

    Qwen3VLModel.preprocess=measured
