"""CPU equivalence and speed probe on actual decoded navigation frames."""
from io import BytesIO
import random
import statistics
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor

from navigation_stage2_common import GROUPS, ROOT, digest, write
from navigation_w4a16_fast_pixels_20261205 import LIBRARY, RgbPatch, SIZE, contract, supports_config


def main():
    processor=AutoImageProcessor.from_pretrained(ROOT/GROUPS['awq']['model'],use_fast=True,local_files_only=True)
    assert type(processor).__name__=='Qwen2VLImageProcessorFast' and supports_config(processor)
    packer=RgbPatch(type(processor).preprocess,processor)
    dataset=ROOT/'logs/navigation_w4a16_latency_20261205/pilot4_baseline_awq_gptq_v1/awq/chunk01/attempt01/00_awq_w4a16_baseline/navigation'
    images=[]
    sources=[]
    for ep in sorted(dataset.glob('episode_*')):
        frames=sorted(ep.glob('frame_*.png'))
        for i in (0,len(frames)//2,len(frames)-1):
            f=frames[i]
            encoded=BytesIO()
            with Image.open(f) as img:
                img.convert('RGB').save(encoded,'JPEG')
            images.append(Image.open(BytesIO(encoded.getvalue())).convert('RGB'))
            sources.append(dict(path=f.relative_to(ROOT).as_posix(),sha256=digest(f)))
    images.append(Image.fromarray(np.random.default_rng(7).integers(0,256,(480,640,3),dtype=np.uint8)))
    assert len(images)==13
    def native(im):
        return processor(images=im,videos=None,size=SIZE,return_tensors='pt')
    methods={'native':native}
    for threads in (1,2,4,8):
        def packed(image,workers=threads):
            packer.threads=workers
            return packer.pack(image)
        for image in images:
            packer.assert_exact(native(image),packed(image))
        methods[f'packed_{threads}']=packed
    samples={key:[] for key in methods}
    order=list(methods)
    rng=random.Random(7)
    with torch.inference_mode():
        for _ in range(6):
            for image in images[:-1]:
                rng.shuffle(order)
                for key in order:
                    t=time.perf_counter()
                    value=methods[key](image)
                    samples[key].append((time.perf_counter()-t)*1000)
                    del value
    med={k:statistics.median(v) for k,v in samples.items()}
    run=dict(exact_images=len(images),samples_ms=samples,median_ms=med,frame_sources=sources,
             torch_threads=torch.get_num_threads(),processor=type(processor).__name__,contract=contract())
    out=(ROOT/LIBRARY).parent/'cpu_probe.json'
    write(out,run)
    print('EXACT',len(images),'MEDIAN_MS',med,'THREADS',torch.get_num_threads(),flush=True)


if __name__=='__main__':
    main()
