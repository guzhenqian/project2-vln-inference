"""CPU-only byte, downstream mutation, case reset and handoff timing checks."""
import argparse
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace

import torch
from transformers import AutoImageProcessor
from transformers.feature_extraction_utils import BatchFeature
from lmdeploy.pytorch.models.qwen2_5_vl import Qwen2_5_VLInputProcessor
from lmdeploy.serve.vl_async_engine import VLAsyncEngine
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.vl.model.qwen3 import Qwen3VLModel

from check_navigation_awq_dart_request import prepare_input
from navigation_stage2_common import ROOT, GROUPS, write
from run_navigation_w4a8_vision_baseline_20261204 import save
import navigation_vision_cache_selective_next_20261204 as visual
import navigation_w4a8_jpeg_preprocess_next_20261204 as jpeg
import navigation_w4a16_host_shared_20261205 as shared


def clone(item):
    return BatchFeature(data={k:(v.clone() if isinstance(v,torch.Tensor) else deepcopy(v)) for k,v in item.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision',type=int,default=1)
    args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'This probe is CPU-only'
    out=ROOT/'logs/navigation_w4a16_latency_20261205'/f'host_shared_cpu_v{args.revision}'
    out.mkdir(parents=True,exist_ok=False)
    os.environ['PROJECT2_STAGE2_RUN_DIR']=str(out)
    cfg=ROOT/GROUPS['awq']['model']
    processor=AutoImageProcessor.from_pretrained(cfg,use_fast=True,local_files_only=True)
    tokenizer=Tokenizer(str(cfg))
    model=object.__new__(Qwen3VLModel)
    model.processor=SimpleNamespace(image_processor=processor)
    model.image_token_id=json.loads((cfg/'config.json').read_bytes())['image_token_id']
    input_processor=Qwen2_5_VLInputProcessor(None)
    raw_convert=VLAsyncEngine.async_convert_to_pil_images
    raw_preprocess=Qwen3VLModel.preprocess
    original_input=Qwen2_5_VLInputProcessor.preprocess_input
    jpeg.CAPACITY,jpeg.CPU_PIXEL_BYTES=200,1450*2**20
    native_contract=jpeg.contract
    jpeg.contract=lambda: dict(native_contract(),tensors='private pixel storage shared through version-guarded views; independent metadata')
    write(out/'launch.json',dict(host_shared_contract=shared.contract(),jpeg_preprocess_contract=jpeg.contract()))
    visual.install('cpu')
    jpeg.install(out)
    shared.install(out)
    payloads=[json.loads(prepare_input(1.,i,'navigation')[-1])['messages'] for i in (0,1)]
    reference={}
    for key,body in enumerate(payloads):
        converted=asyncio.run(raw_convert(deepcopy(body)))
        reference[key]=raw_preprocess(model,converted)[-1]['content']
    with torch.inference_mode():
        sequence=[('warm',0),('warm',1),('case1',1),('case1',1),('case2',1),('case2',0),('flush',1)]
        checked=0
        for i,(epoch,key) in enumerate(sequence):
            save(out/'vision_cache_epoch.json',dict(epoch=epoch))
            messages=asyncio.run(VLAsyncEngine.async_convert_to_pil_images(deepcopy(payloads[key])))
            got=model.preprocess(messages)[-1]['content']
            expected=reference[key]
            for a,b in zip(got,expected,strict=True):
                for field,value in b.items():
                    if isinstance(value,torch.Tensor):
                        assert torch.equal(a[field].contiguous().view(torch.uint8),value.contiguous().view(torch.uint8))
                    else:
                        assert a[field]==value
            prompt='<IMAGE_TOKEN>'.join(['sample']*(len(got)+1))
            packed=model.to_pytorch_aux([dict(role='preprocess',content=got)],prompt,'<IMAGE_TOKEN>',tokenizer,True)
            baseline=model.to_pytorch_aux([dict(role='preprocess',content=[clone(v) for v in expected])],
                                          prompt,'<IMAGE_TOKEN>',tokenizer,True)
            actual=input_processor.preprocess_input(packed['input_ids'],packed['multimodal'])
            control=original_input(input_processor,baseline['input_ids'],baseline['multimodal'])
            assert actual.input_ids==control.input_ids
            for a,b in zip(actual.input_multimodals['image'],control.input_multimodals['image'],strict=True):
                assert (a.start,a.end)==(b.start,b.end) and torch.equal(a.data,b.data)
            data=json.loads((out/f'host_shared_request_{i:04d}.json').read_bytes())
            assert len(data['reset_previous_entries'])==int(i==0 or sequence[i-1][0]!=epoch)
            if i in (2,4):
                assert data['insertions']>0
            if i==3:
                assert data['insertions']==0 and data['hits']==len(got)
            checked+=len(got)
    # Both ordinary and inference tensors must detect attempted downstream writes.
    mutations=[]
    for inference in (False,True):
        with torch.inference_mode(inference):
            item=clone(reference[0][0])
            state=shared.Shares()
            held=state.duplicate(item)
            outgoing=state.duplicate(held)
            assert id(outgoing)!=id(held) and outgoing['pixel_values'].data_ptr()==held['pixel_values'].data_ptr()
            outgoing['pixel_values'].view(-1)[0]+=1
            try:
                state.finish()
            except AssertionError:
                mutations.append(inference)
    assert mutations==[False,True]
    # Mixed order and the same nine fixed images for the two handoff methods.
    state=shared.Shares()
    source=[clone(v) for v in reference[1]]
    cached=[state.duplicate(item) for item in source]
    state.finish()
    rng=random.Random(7)
    samples={'clone':[],'shared':[]}
    with torch.inference_mode():
        for rep in range(14):
            order=list(samples)
            rng.shuffle(order)
            for name in order:
                start=time.perf_counter()
                outputs=[clone(v) if name=='clone' else state.duplicate(v) for v in cached]
                if name=='shared': state.finish()
                elapsed=(time.perf_counter()-start)*1000
                if rep>=2:samples[name].append(elapsed)
                del outputs
    result=dict(status='passed',geometry='actual frozen two-image / nine-image requests',image_slots_checked=checked,
                native_downstream_inputs_exact=True,mutations_detected=mutations,case_cold_clear=True,
                samples_per_nine_image_handoff_ms=samples,median_ms={k:statistics.median(v) for k,v in samples.items()},
                torch_threads=torch.get_num_threads(),contract=shared.contract())
    write(out/'cpu_probe.json',result)
    print('EXACT',checked,'MEDIAN_NINE_IMAGES_MS',result['median_ms'],'THREADS',torch.get_num_threads())


if __name__=='__main__':
    main()
