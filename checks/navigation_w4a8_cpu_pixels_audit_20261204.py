"""Excluded bytewise gates and lightweight formal receipts for CPU pixel reuse."""
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
from pathlib import Path
import threading
import time

from navigation_latency_vision_cpu_cache_v2_20261120 import GUARDS

WARMUP_EPOCH = 'cpu_pixel_excluded_natural_warmups_20261204'


def contract(audit_mode='warmups'):
    assert audit_mode in ('warmups', 'all')
    return dict(schema='cpu_pixels_audited_20261204/v1', max_slots=200, max_bytes=1500*2**20,
        storage='CPU native preprocessor tensors with private caller clones',
        key='Actual decoded RGB bytes and size plus full processor.to_dict and actual call options',
        visual_encoder='Original full image batch, all slots and native FP16 features; no visual-feature cache',
        epoch_file='vision_cache_epoch.json', actual_reset='Before every real evaluator environment reset',
        audit_mode=audit_mode,
        bytewise_scope='First two excluded natural input warmups' if audit_mode == 'warmups' else 'All requests; validation only, no performance claim',
        formal_tensor_sha='Not scanned in main performance arm; immutable native entry identity and hit/miss receipts only',
        performance_claim_allowed=audit_mode == 'warmups')


def install(run_dir, audit_mode='warmups'):
    import torch
    from lmdeploy.pytorch.models import qwen3_vl
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    import navigation_w4a8_cpu_pixels_20261204 as core
    directory = Path(run_dir)
    launch = json.loads((directory/'launch.json').read_text(encoding='utf-8'))
    assert launch['cpu_pixel_cache_contract'] == contract(audit_mode)
    package_root = Path(qwen3_vl.__file__).parents[3]
    for name,expected in GUARDS.items():
        assert hashlib.sha256((package_root/name).read_bytes()).hexdigest() == expected, name
    assert Path(Qwen3VLModel.preprocess.__code__.co_filename).resolve() == (package_root/'lmdeploy/vl/model/qwen3.py').resolve()
    control = directory/'vision_cache_epoch.json'
    with control.open('x',encoding='utf-8') as f:
        json.dump(dict(epoch=WARMUP_EPOCH,reason='Excluded natural inputs, replaced by actual evaluator reset'),f)
    active = ContextVar('cpu_pixel_audit_20261204',default=None)
    original_get = core.PixelLRU.get

    def tensor_evidence(features):
        return {name:dict(shape=list(t.shape),dtype=str(t.dtype),
            sha256=hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
            for name,t in features.items()}

    @wraps(original_get)
    def audited_get(self, namespace, image, get_native):
        request = active.get()
        assert request is not None
        output,hit = original_get(self,namespace,image,get_native)
        size = sum(t.numel()*t.element_size() for t in output.values())
        item = dict(hit=hit,returned_bytes=size,
            output_geometry={name:dict(shape=list(t.shape),dtype=str(t.dtype)) for name,t in output.items()},
            actual_tensor_sha_performed=False,native_recomputed=False)
        if size <= self.max_bytes:
            key = next(reversed(self.items))
            assert key[0] == namespace and key[1] == image.size
            item['immutable_source'] = dict(rgb_sha256=key[2].hex(),rgb_size=list(key[1]),
                processor_options_sha256=hashlib.sha256(namespace[0]+namespace[1]).hexdigest())
        if request['verify']:
            native = get_native()
            candidate_sha,reference_sha = tensor_evidence(output),tensor_evidence(native)
            equal = candidate_sha == reference_sha and all(
                bool(torch.isfinite(output[name]).all()) and bool(torch.isfinite(native[name]).all())
                and torch.equal(output[name].contiguous().view(torch.uint8),native[name].contiguous().view(torch.uint8))
                for name in output)
            item.update(actual_tensor_sha_performed=True,native_recomputed=True,
                returned_tensor=candidate_sha,native_tensor=reference_sha,bitwise_passed=equal)
            request['images'].append(item)
            assert equal, 'CPU pixel cache differs from original processor; stop without relaxing byte gate'
        else:
            request['images'].append(item)
        return output,hit

    core.PixelLRU.get = audited_get
    cache = core.install(directory)
    original_preprocess = Qwen3VLModel.preprocess
    counter = 0
    lock = threading.RLock()
    passed_warmups = set()

    @wraps(original_preprocess)
    def preprocess(self,messages,mm_processor_kwargs=None):
        nonlocal counter
        with lock:
            epoch = json.loads(control.read_bytes())['epoch']
            warmup = epoch == WARMUP_EPOCH
            if warmup:
                assert counter in (0,1), 'Only two preregistered natural validation warmups'
            else:
                assert passed_warmups == {0,1}, 'Both CPU pixel warmups required before formal reuse'
            request = dict(index=counter,epoch=epoch,verify=warmup or audit_mode == 'all',images=[],
                cache_before=dict(entries=len(cache.items),bytes=cache.nbytes,epoch=cache.epoch),
                scope='excluded_natural_input' if warmup else 'all_request_validation' if audit_mode == 'all' else 'formal_no_tensor_scan')
            token = active.set(request)
            try:
                result = original_preprocess(self,messages,mm_processor_kwargs)
                if warmup:
                    assert len(request['images']) == (2 if counter == 0 else 9), 'Unexpected natural warmup layout'
                    assert all(i['bitwise_passed'] for i in request['images'])
                    passed_warmups.add(counter)
                request['passed'] = True
            except BaseException as exc:
                request.update(passed=False,error=repr(exc))
                raise
            finally:
                active.reset(token)
                request.update(cache_after=dict(entries=len(cache.items),bytes=cache.nbytes,epoch=cache.epoch),
                    completed_time_ns=time.time_ns())
                with (directory/f'cpu_pixel_audit_{counter:04d}.json').open('x',encoding='utf-8') as f:
                    json.dump(request,f,ensure_ascii=False,indent=2,allow_nan=False)
                    f.write('\n')
                counter += 1
            return result

    Qwen3VLModel.preprocess = preprocess
    with (directory/'cpu_pixel_cache_install.json').open('x',encoding='utf-8') as f:
        json.dump(dict(contract=contract(audit_mode),guarded_sources_sha256=GUARDS,
            cache_capacity_slots=cache.max_slots,cache_capacity_bytes=cache.max_bytes,
            warmup_epoch=WARMUP_EPOCH,formal_vision_batch_unchanged=True),f,indent=2)
    return cache
