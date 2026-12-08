"""Exact CPU image-preprocessor cache. The native visual encoder still receives every slot."""
from collections import OrderedDict
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import threading


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def fresh_features(features):
    from transformers.feature_extraction_utils import BatchFeature

    assert set(features) == {'pixel_values', 'image_grid_thw'}
    assert all(v.device.type == 'cpu' for v in features.values())
    # LMDeploy appends per-image metadata and owns its tensors after this call.
    return BatchFeature(data={name: tensor.clone() for name, tensor in features.items()})


class PixelLRU:
    def __init__(self, max_slots=200, max_bytes=1500*2**20):
        self.max_slots = max_slots
        self.max_bytes = max_bytes
        self.items = OrderedDict()
        self.epoch = None
        self.nbytes = 0

    def reset(self, epoch):
        if epoch != self.epoch:
            self.items.clear()
            self.nbytes = 0
            self.epoch = epoch

    def get(self, namespace, image, get_native):
        assert image.mode == 'RGB'
        key = (namespace, image.size, sha256(image.tobytes()).digest())
        if key in self.items:
            self.items.move_to_end(key)
            return fresh_features(self.items[key][0]), True
        native = get_native()
        # Keep only tensors produced by the original CPU processor. On every
        # path the caller receives a private copy, preserving ownership.
        returned = fresh_features(native)
        size = sum(t.numel()*t.element_size() for t in native.values())
        if size <= self.max_bytes:
            self.items[key] = (native, size)
            self.nbytes += size
            while len(self.items) > self.max_slots or self.nbytes > self.max_bytes:
                _, (_, removed) = self.items.popitem(last=False)
                self.nbytes -= removed
        return returned, False


def install(run_dir):
    from lmdeploy.vl.model.qwen3 import Qwen3VLModel
    from PIL import Image
    import transformers
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

    assert transformers.__version__ == '4.57.6'
    directory = Path(run_dir)
    control = directory/'vision_cache_epoch.json'
    cache = PixelLRU()
    state = ContextVar('w4a8_cpu_pixel_cache', default=None)
    lock = threading.RLock()
    counter = 0
    original_preprocess = Qwen3VLModel.preprocess
    original_image_call = Qwen2VLImageProcessorFast.__call__
    assert original_preprocess.__module__ == 'lmdeploy.vl.model.qwen3'

    @wraps(original_preprocess)
    def preprocess(self, messages, mm_processor_kwargs=None):
        nonlocal counter
        with lock:
            if control.is_file():
                epoch = json.loads(control.read_bytes())['epoch']
            else:
                # Off by default when the evaluator has not announced a case.
                return original_preprocess(self, messages, mm_processor_kwargs)
            cache.reset(epoch)
            processor = self.processor.image_processor
            assert type(processor) is Qwen2VLImageProcessorFast
            stats = {'epoch': epoch, 'index': counter, 'hits': 0, 'misses': 0}
            namespace = sha256(canonical(processor.to_dict())).digest()
            token = state.set((processor, namespace, stats))
            try:
                result = original_preprocess(self, messages, mm_processor_kwargs)
            finally:
                state.reset(token)
            stats.update(entries=len(cache.items), cache_bytes=cache.nbytes)
            with (directory/'cpu_pixel_cache.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(stats, ensure_ascii=False) + '\n')
            counter += 1
            return result

    @wraps(original_image_call)
    def image_call(self, *args, **kwargs):
        active = state.get()
        if active is None:
            return original_image_call(self, *args, **kwargs)
        processor, namespace, stats = active
        assert processor is self and not args
        image = kwargs['images']
        assert isinstance(image, Image.Image) and image.mode == 'RGB'
        options = {key: value for key, value in kwargs.items() if key != 'images'}
        assert options.get('videos') is None and options['return_tensors'] == 'pt'
        output, hit = cache.get((namespace, canonical(options)), image, lambda: original_image_call(self, **kwargs))
        stats['hits' if hit else 'misses'] += 1
        return output

    Qwen3VLModel.preprocess = preprocess
    Qwen2VLImageProcessorFast.__call__ = image_call
    return cache
