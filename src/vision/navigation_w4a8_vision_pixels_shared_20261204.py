"""Strict visual-cache companion with one native image walk and one RGB hash.

The frozen native Qwen preprocess still constructs every original image slot.
Its processor call supplies one shared identity for the exact CPU-pixel LRU
and the independently byte-gated minimum-six visual feature LRU.
Only install() imports model packages. No source from prior trials is changed.
"""
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
from pathlib import Path
import threading
import time

import navigation_vision_cache_strict_20261204 as visual
import navigation_w4a8_cpu_pixels_20261204 as pixels

WARMUP_EPOCH = 'gm_shared_pixels_excluded_warmups_20261204'


def contract(audit_mode='warmups'):
    assert audit_mode in ('warmups', 'all')
    return dict(schema='gm_strict_vision_shared_cpu_pixels_20261204/v1',
        max_slots=200, max_bytes=1500*2**20, audit_mode=audit_mode,
        storage='CPU native preprocessor tensors with private caller clones',
        key='Actual native RGB bytes and size plus full processor configuration and actual call options',
        one_native_collect_images_per_request=True, rgb_hashes_per_image_slot=1,
        shared_identity='The same actual RGB SHA used in PixelLRU supplies the guarded visual-cache identity',
        visual_encoder='Companion strict minimum-six visual-feature cache; full native batch is not always executed',
        preserve_all_input_image_slots=True,
        epoch_file='vision_cache_epoch.json',
        bytewise_scope='First two excluded natural input warmups' if audit_mode == 'warmups'
                       else 'All requests; validation only, no performance claim',
        formal_tensor_sha='Not scanned in main performance arm; immutable native entry identity and hit/miss receipts only',
        performance_claim_allowed=audit_mode == 'warmups')


def install(run_dir, audit_mode='warmups'):
    import torch
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    from lmdeploy.pytorch.models import qwen3_vl
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

    directory = Path(run_dir)
    launch = json.loads((directory/'launch.json').read_bytes())
    assert launch['cpu_pixel_cache_contract'] == contract(audit_mode)
    assert launch['vision_cache_contract'] == visual.contract('cpu')
    package_root = Path(qwen3_vl.__file__).parents[3]
    for name, expected in visual.GUARDS.items():
        assert hashlib.sha256((package_root/name).read_bytes()).hexdigest() == expected, name
    native_preprocess = Qwen3VLModel.preprocess
    native_image_call = Qwen2VLImageProcessorFast.__call__
    assert Path(native_preprocess.__code__.co_filename).resolve() == (package_root/'lmdeploy/vl/model/qwen3.py').resolve()
    assert native_image_call.__module__.startswith('transformers.')

    # The visual adapter first verifies the entirely native hook chain. We then
    # replace only its known image-identity wrapper with the shared implementation;
    # native model/input processors and the strict four-feature gates remain installed.
    visual.install('cpu')
    assert Path(Qwen3VLModel.preprocess.__code__.co_filename).resolve() == Path(visual.__file__).resolve()
    cache = pixels.PixelLRU()
    active = ContextVar('gm_shared_cpu_pixels_20261204', default=None)
    lock = threading.RLock()
    counter = 0
    passed_warmups = set()
    control = directory/'vision_cache_epoch.json'
    with control.open('x', encoding='utf-8') as stream:
        json.dump(dict(epoch=WARMUP_EPOCH, reason='Excluded shared-preprocess/visual numerical warmups'), stream)

    def tensor_evidence(features):
        return {name:dict(shape=list(t.shape), dtype=str(t.dtype),
            sha256=hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
            for name,t in features.items()}

    @wraps(native_image_call)
    def image_call(self, *args, **kwargs):
        request = active.get()
        if request is None:
            return native_image_call(self, *args, **kwargs)
        assert self is request['processor'] and not args
        image = kwargs['images']
        assert isinstance(image, Image.Image) and image.mode == 'RGB'
        options = {key:value for key,value in kwargs.items() if key != 'images'}
        assert options.get('videos') is None and options['return_tensors'] == 'pt'
        namespace = (request['processor_namespace'], pixels.canonical(options))
        native = lambda: native_image_call(self, **kwargs)
        output, hit = cache.get(namespace, image, native)
        size = sum(t.numel()*t.element_size() for t in output.values())
        assert size <= cache.max_bytes, 'Unsupported image larger than fixed CPU cache budget'
        key = next(reversed(cache.items))
        assert key[0] == namespace and key[1] == image.size
        rgb_sha = key[2].hex()
        grid = output['image_grid_thw']
        assert grid.device.type == 'cpu' and tuple(grid.shape) == (1,3)
        values = grid.tolist()[0]
        assert values[0] == 1 and output['pixel_values'].shape[0] == values[0]*values[1]*values[2]
        identity = dict(rgb_sha256=rgb_sha, rgb_size=list(image.size), rgb_mode='RGB',
                        rgb_bytes=image.size[0]*image.size[1]*3,
                        processor_sha256=request['visual_processor_sha256'], native_grid=values)
        item = dict(hit=hit, returned_bytes=size,
            output_geometry={name:dict(shape=list(t.shape),dtype=str(t.dtype)) for name,t in output.items()},
            actual_tensor_sha_performed=False, native_recomputed=False,
            immutable_source=dict(rgb_sha256=rgb_sha,rgb_size=list(image.size),
                processor_options_sha256=hashlib.sha256(namespace[0]+namespace[1]).hexdigest()),
            visual_identity=identity, shared_actual_rgb_hash=True)
        if request['verify']:
            reference = native()
            actual_sha, reference_sha = tensor_evidence(output), tensor_evidence(reference)
            passed = actual_sha == reference_sha and all(
                bool(torch.isfinite(output[name]).all()) and bool(torch.isfinite(reference[name]).all())
                and torch.equal(output[name].contiguous().view(torch.uint8),reference[name].contiguous().view(torch.uint8))
                for name in output)
            item.update(actual_tensor_sha_performed=True,native_recomputed=True,
                        returned_tensor=actual_sha,native_tensor=reference_sha,bitwise_passed=passed)
            assert passed, 'Shared CPU pixels differ from original processor'
        request['images'].append(item)
        # Native preprocess appends image size/token metadata to this private clone.
        output[visual.IDENTITY_KEY] = identity
        return output

    @wraps(native_preprocess)
    def preprocess(self, messages, mm_processor_kwargs=None):
        nonlocal counter
        with lock:
            epoch = json.loads(control.read_bytes())['epoch']
            warmup = epoch == WARMUP_EPOCH
            if warmup:
                assert counter in (0,1), 'Exactly two excluded natural warmups'
            else:
                assert passed_warmups == {0,1}, 'Both strict pixel warmups required'
            processor = self.processor.image_processor
            assert type(processor) is Qwen2VLImageProcessorFast
            config = processor.to_dict()
            configuration = dict(configuration=config,effective_size=self.get_processor_args(mm_processor_kwargs),
                mm_processor_kwargs=mm_processor_kwargs,
                processor_class=type(processor).__module__+'.'+type(processor).__qualname__,
                guarded_source_sha256=visual.GUARDS)
            processor_sha = visual.sha(visual.canonical(configuration))
            request = dict(index=counter,epoch=epoch,verify=warmup or audit_mode == 'all',images=[],
                cache_before=dict(entries=len(cache.items),bytes=cache.nbytes,epoch=cache.epoch),
                scope='excluded_natural_input' if warmup else 'all_request_validation' if audit_mode == 'all' else 'formal_no_tensor_scan')
            cache.reset(epoch)
            internal = dict(request, processor=processor,
                            processor_namespace=hashlib.sha256(pixels.canonical(config)).digest(),
                            visual_processor_sha256=processor_sha)
            token = active.set(internal)
            try:
                result = native_preprocess(self,messages,mm_processor_kwargs)
                groups = [m['content'] for m in result if m['role'] == 'preprocess']
                assert len(groups) == 1 and len(groups[0]) == len(request['images'])
                assert all(item[visual.IDENTITY_KEY] == audit['visual_identity']
                           for item,audit in zip(groups[0],request['images']))
                if warmup:
                    assert len(request['images']) == (2 if counter == 0 else 9)
                    assert all(item['bitwise_passed'] for item in request['images'])
                    passed_warmups.add(counter)
                request['passed'] = True
                if processor_sha not in visual._PROCESSOR_RECEIPTS:
                    visual.write(directory,'vision_cache_processor_'+processor_sha+'.json',
                        dict(kind='trusted_shared_RGB_processor',processor_sha256=processor_sha,configuration=configuration,
                             shared_preprocessor_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
                    visual._PROCESSOR_RECEIPTS.add(processor_sha)
            except BaseException as exc:
                request.update(passed=False,error=repr(exc))
                raise
            finally:
                active.reset(token)
                request.update(cache_after=dict(entries=len(cache.items),bytes=cache.nbytes,epoch=cache.epoch),
                    completed_time_ns=time.time_ns(),one_native_image_walk=True,
                    rgb_hashes=len(request['images']),separate_visual_rgb_walk=False)
                with (directory/f'cpu_pixel_audit_{counter:04d}.json').open('x',encoding='utf-8') as stream:
                    json.dump(request,stream,ensure_ascii=False,indent=2,allow_nan=False)
                stats=dict(epoch=epoch,index=counter,hits=sum(item['hit'] for item in request['images']),
                    misses=sum(not item['hit'] for item in request['images']),entries=len(cache.items),cache_bytes=cache.nbytes)
                with (directory/'cpu_pixel_cache.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(stats,ensure_ascii=False)+'\n')
                counter += 1
            return result

    Qwen3VLModel.preprocess = preprocess
    Qwen2VLImageProcessorFast.__call__ = image_call
    with (directory/'cpu_pixel_cache_install.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(contract=contract(audit_mode),guarded_sources_sha256=visual.GUARDS,
            cache_capacity_slots=cache.max_slots,cache_capacity_bytes=cache.max_bytes,warmup_epoch=WARMUP_EPOCH,
            formal_vision_batch_unchanged=False,formal_image_slots_unchanged=True,
            native_visual_batch_policy='Independent strict6/8/9 feature cache; native full batch when required',
            shared_rgb_identity=True,one_native_collect_images_per_request=True,
            shared_adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),stream,indent=2)
    return cache
