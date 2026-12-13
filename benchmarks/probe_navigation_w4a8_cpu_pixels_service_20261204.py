"""CPU-only adapter integration with the actual frozen native image processor."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import torch
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from lmdeploy.vl.model.qwen3 import Qwen3VLModel
import navigation_w4a8_cpu_pixels_audit_20261204 as audit


def main():
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    root = Path(__file__).resolve().parents[1]
    model = root/'models/SimpleVLN_Qwen3VL_4B_RL_AWQ_learning_20261104'
    processor = Qwen2VLImageProcessorFast.from_pretrained(model,local_files_only=True)
    images = [Image.new('RGB',(640,480),(i*17,i*23,i*29)) for i in range(9)]
    holder = SimpleNamespace(processor=SimpleNamespace(image_processor=processor),image_token_id=151655)
    holder.get_processor_args = lambda kwargs:(processor.size['shortest_edge'],processor.size['longest_edge'])
    chosen = []
    holder.collect_images = lambda messages:[(image,{}) for image in chosen]
    with tempfile.TemporaryDirectory(prefix='project2_pixel_service_cpu_') as tmp:
        directory = Path(tmp)
        (directory/'launch.json').write_text(json.dumps(dict(cpu_pixel_cache_contract=audit.contract('warmups'))))
        cache = audit.install(directory,'warmups')
        chosen[:] = [images[0],images[0]]
        Qwen3VLModel.preprocess(holder,[dict(role='user',content=[])])
        chosen[:] = images
        Qwen3VLModel.preprocess(holder,[dict(role='user',content=[])])
        warmups = [json.loads((directory/f'cpu_pixel_audit_{i:04d}.json').read_text()) for i in (0,1)]
        assert all(row['passed'] and row['verify'] for row in warmups)
        assert sum(x['hit'] for x in warmups[0]['images']) == 1
        assert all(x['bitwise_passed'] and x['native_recomputed'] and x['actual_tensor_sha_performed']
                   for row in warmups for x in row['images'])
        (directory/'vision_cache_epoch.json').write_text(json.dumps(dict(epoch='formal_case_A')))
        chosen[:] = [images[0],images[0]]
        Qwen3VLModel.preprocess(holder,[dict(role='user',content=[])])
        formal = json.loads((directory/'cpu_pixel_audit_0002.json').read_text())
        assert formal['passed'] and not formal['verify']
        assert formal['cache_before']['epoch'] == audit.WARMUP_EPOCH
        assert formal['cache_after']['epoch'] == 'formal_case_A' and len(cache.items) == 1
        assert [i['hit'] for i in formal['images']] == [False,True]
        assert all(not i['native_recomputed'] and not i['actual_tensor_sha_performed'] for i in formal['images'])
        assert all('immutable_source' in i for i in formal['images'])
        (directory/'vision_cache_epoch.json').write_text(json.dumps(dict(epoch='formal_case_B')))
        Qwen3VLModel.preprocess(holder,[dict(role='user',content=[])])
        second = json.loads((directory/'cpu_pixel_audit_0003.json').read_text())
        assert [i['hit'] for i in second['images']] == [False,True]
        assert second['cache_after']['epoch'] == 'formal_case_B'
    for image in images:
        image.close()
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True,device='cpu',cuda_initialized=False,
        real_native_processor=True,synthetic_RGB_images=True,
        excluded_2_and_9_image_warmup_byte_checks=11,
        formal_no_tensor_scan_or_reference_recompute=True,
        actual_epoch_reset_and_within_request_hit=True,
        scope='CPU adapter integration; no GPU/model/navigation performance claim'),indent=2))


if __name__ == '__main__':
    main()
