"""Bounded per-image owned GPU storage plus CPU-cold LRU; no import-time CUDA."""
from collections import OrderedDict

IMAGE_BYTES = 4 * 300 * 2560 * 2


class TieredLRU:
    def __init__(self, capacity=200, hot_capacity=64):
        assert 1 <= hot_capacity <= capacity
        self.capacity = capacity
        self.hot_capacity = hot_capacity
        self.entries = OrderedDict()
        self.hot = OrderedDict()
        self.bytes = self.cpu_bytes = self.gpu_bytes = 0
        self.evictions = 0
        self.device = None
        self.protected = set()
        self.counters = dict(h2d_feature_bytes=0,d2h_feature_bytes=0,d2d_feature_bytes=0,
                             gpu_hit_distinct=0,cpu_hit_distinct=0,promotions=0,demotions=0)

    def _check(self):
        assert len(self.entries) <= self.capacity and len(self.hot) <= self.hot_capacity
        assert self.gpu_bytes == len(self.hot)*IMAGE_BYTES
        assert self.bytes == self.cpu_bytes+self.gpu_bytes == len(self.entries)*IMAGE_BYTES
        assert self.gpu_bytes <= self.hot_capacity*IMAGE_BYTES

    def _drop(self, key):
        storage = self.entries.pop(key)
        if key in self.hot:
            del self.hot[key]
            self.gpu_bytes -= IMAGE_BYTES
        else:
            assert storage.device.type == 'cpu'
            self.cpu_bytes -= IMAGE_BYTES
        self.bytes -= IMAGE_BYTES

    def _room_on_gpu(self):
        if len(self.hot) < self.hot_capacity:
            return
        victim = next((key for key in self.hot if key not in self.protected), None)
        assert victim is not None, 'Current request exceeds fixed GPU hot capacity'
        # The single owned storage is moved as a whole. No native full-batch
        # views are retained, and the old GPU allocation is released before a
        # new cache allocation is requested. Current-request images are protected.
        self.entries[victim] = self.entries[victim].to(device='cpu',non_blocking=False)
        del self.hot[victim]
        self.gpu_bytes -= IMAGE_BYTES
        self.cpu_bytes += IMAGE_BYTES
        self.counters['demotions'] += 1
        self.counters['d2h_feature_bytes'] += IMAGE_BYTES

    def lookup(self, keys):
        self.protected = set(keys)
        assert len(self.protected) <= self.hot_capacity
        hits = {}
        for key in dict.fromkeys(keys):
            if key not in self.entries:
                continue
            if key in self.hot:
                self.counters['gpu_hit_distinct'] += 1
            else:
                self._room_on_gpu()
                self.entries[key] = self.entries[key].to(device=self.device,non_blocking=False)
                self.cpu_bytes -= IMAGE_BYTES
                self.gpu_bytes += IMAGE_BYTES
                self.hot[key] = None
                self.counters['cpu_hit_distinct'] += 1
                self.counters['promotions'] += 1
                self.counters['h2d_feature_bytes'] += IMAGE_BYTES
            self.hot.move_to_end(key)
            self.entries.move_to_end(key)
            storage = self.entries[key]
            assert storage.device == self.device and storage.is_contiguous()
            hits[key] = tuple(storage.unbind(0))
        self._check()
        return hits

    def put(self, key, features):
        import torch
        assert len(features) == 4 and all(tuple(t.shape)==(300,2560) and
            str(t.dtype)=='torch.float16' and t.device.type=='cuda' for t in features)
        device = features[0].device
        assert all(t.device == device for t in features)
        if self.device is None:
            self.device = device
        assert self.device == device
        if key in self.entries:
            self._drop(key)
        if len(self.entries) == self.capacity:
            victim = next((value for value in self.entries if value not in self.protected), None)
            assert victim is not None
            self._drop(victim)
            self.evictions += 1
        self._room_on_gpu()
        # stack is one independently owned per-image allocation. Merely using
        # contiguous() on a native slice could retain an entire nine-image batch.
        storage = torch.stack(tuple(t.detach() for t in features),dim=0)
        assert tuple(storage.shape)==(4,300,2560) and storage.is_contiguous()
        assert storage.numel()*storage.element_size()==IMAGE_BYTES
        assert storage.untyped_storage().nbytes()==IMAGE_BYTES
        self.entries[key] = storage
        self.hot[key] = None
        self.bytes += IMAGE_BYTES
        self.gpu_bytes += IMAGE_BYTES
        self.counters['d2d_feature_bytes'] += IMAGE_BYTES
        self._check()

    def touch_slots(self, keys):
        for key in keys:
            assert key in self.entries and key in self.hot
            self.entries.move_to_end(key)
            self.hot.move_to_end(key)
        self._check()

    def clear(self):
        before = dict(entries=len(self.entries),bytes=self.bytes)
        self.entries.clear()
        self.hot.clear()
        self.protected.clear()
        self.bytes = self.cpu_bytes = self.gpu_bytes = 0
        self._check()
        return before

    def discard_for_numeric_gate(self, keys):
        removed = 0
        for key in keys:
            assert key in self.entries
            self._drop(key)
            removed += IMAGE_BYTES
        self._check()
        return removed

    def snapshot(self):
        return dict(self.counters,cpu_cache_bytes=self.cpu_bytes,gpu_cache_bytes=self.gpu_bytes,
                    gpu_cache_entries=len(self.hot),cpu_cache_entries=len(self.entries)-len(self.hot),
                    cache_total_logical_bytes=self.bytes,gpu_budget_bytes=self.hot_capacity*IMAGE_BYTES)
