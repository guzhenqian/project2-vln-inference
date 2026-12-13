"""Selective strict visual encoding plus fixed 64-image GPU-hot/CPU-cold storage."""
import hashlib
from pathlib import Path

import navigation_vision_cache_selective_next_20261204 as selective
import navigation_vision_cache_strict_20261204 as strict
import navigation_vision_tiered_helper_20261204 as helper
from navigation_vision_tiered_lru_20261204 import TieredLRU, IMAGE_BYTES

HOT_CAPACITY = 64
TOTAL_CAPACITY = 200
CARD_LIMIT_BYTES = 12*1024**3
TRANSIENT_RESERVE_BYTES = 512*1024**2
_BASE_CONTRACT = selective.contract
_BASE_STATE = strict.State
_INSTALLED = False


def contract(mode):
    value = _BASE_CONTRACT(mode)
    value.update(schema='navigation_vision_selective_gpu64_20261204/v1',
        storage='gpu_hot64_cpu_cold',capacity=TOTAL_CAPACITY,gpu_hot_capacity=HOT_CAPACITY,
        gpu_hot_budget_bytes=HOT_CAPACITY*IMAGE_BYTES,
        storage_shape_per_image=[4,300,2560],storage_dtype='float16',
        owned_storage='Each image owns exactly one contiguous feature allocation; no retained native-batch slice',
        transfer='One whole-image promotion/demotion; current request protected from GPU eviction; all costs remain in HTTP',
        whole_card_limit_bytes=CARD_LIMIT_BYTES,startup_transient_reserve_bytes=TRANSIENT_RESERVE_BYTES,
        memory_acceptance='Startup free-memory budget guard plus separately sampled whole-card peak must stay within12GiB; logical cache bytes are not card peak')
    return value


class TieredState(_BASE_STATE):
    def __init__(self,model):
        import torch
        super().__init__(model)
        assert not self.lru.entries
        free,total = torch.cuda.mem_get_info()
        limit = min(total,CARD_LIMIT_BYTES)
        used = total-free
        assert used+HOT_CAPACITY*IMAGE_BYTES+TRANSIENT_RESERVE_BYTES <= limit, 'Insufficient headroom for frozen GPU64 budget under12GiB'
        self.lru = TieredLRU(TOTAL_CAPACITY,HOT_CAPACITY)
        self.tiered_copy_passed = False
        strict.write(self.directory,'vision_tiered_install.json',dict(
            kind='gpu64_cpu_cold_install',gpu_hot_capacity=HOT_CAPACITY,total_capacity=TOTAL_CAPACITY,
            gpu_hot_budget_bytes=HOT_CAPACITY*IMAGE_BYTES,whole_card_limit_bytes=CARD_LIMIT_BYTES,
            startup_free_bytes=free,startup_total_bytes=total,startup_used_bytes=used,
            startup_transient_reserve_bytes=TRANSIENT_RESERVE_BYTES,
            startup_budget_guard_passed=True,
            actual_gpu_cache_bytes_initial=self.lru.gpu_bytes,
            adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            full_four_feature_byte_gates_required=True,
            storage_semantics='Each key owns a complete stacked main+threeDeepStack image; no arithmetic during copies'))


def install(mode):
    global _INSTALLED
    assert mode == 'cpu', 'Use the inherited cache-enabled flag; storage is explicitly gpu_hot64_cpu_cold'
    if _INSTALLED:
        return True
    selective.install(mode)
    # These mutations are local to the new service process. Existing selective
    # files, encoder rules, source guards and all strict numerical gates stay fixed.
    strict.contract = contract
    strict.State = TieredState
    selective._CACHE_IMPL = helper.cached_visual
    _INSTALLED = True
    return True
