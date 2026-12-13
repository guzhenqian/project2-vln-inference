"""Independent bounded GPU-hot/CPU-cold assembly; encoder policy is injected unchanged."""
import navigation_latency_vision_cpu_cache_v2_20261120 as legacy
import navigation_vision_cache_strict_padding_20261204 as native_layout


def padding_plan(indices):
    return native_layout.padding_plan(indices)


def cache_eligible(grids):
    return native_layout.cache_eligible(grids)


def _copy_gate(state, splits):
    """Force real GPU/CPU migrations using a separate excluded two-hot fixture."""
    import navigation_vision_cache_strict_20261204 as strict
    from navigation_vision_tiered_lru_20261204 import TieredLRU
    from navigation_latency_vision_qmax_20261120 import _compare_features
    index = state.model._fix_index
    assert index == 1 and state.model._fix_plan[index] == dict(phase='input_warmup',sample=1,tokens=0,repeat=0)
    trial = TieredLRU(9,2)
    originals = [tuple(parts[i] for parts in splits) for i in range(9)]
    for i,features in enumerate(originals):
        assert not trial.lookup([str(i)])
        trial.put(str(i),features)
        trial.touch_slots([str(i)])
    assert trial.counters['demotions'] == 7
    comparisons = []
    for i in (0,8,1,7,2,6,3,5,4):
        features = trial.lookup([str(i)])[str(i)]
        checked = _compare_features((originals[i][0],list(originals[i][1:])),
                                    (features[0],list(features[1:])))
        comparisons.append(dict(image_slot=i,comparison=checked))
        trial.touch_slots([str(i)])
        del features
    passed = all(row['comparison']['passed'] for row in comparisons)
    strict.write(state.directory,'vision_tiered_copy_gate_0001.json',dict(
        kind='excluded_real_tier_migration_byte_gate',passed=passed,
        fixture_hot_capacity=2,formal_hot_capacity=64,fixture_total_capacity=9,
        scope='Independent fixture forces actual whole-image GPU-to-CPU-to-GPU migration; main formal cache policy is not changed',
        comparisons=comparisons,transfer_stats=trial.snapshot()))
    trial.clear()
    assert passed, 'GPU/CPU tier migration changed a visual feature byte'
    state.tiered_copy_passed = True


def cached_visual(original, state, grids, identities, pixels, cu, rotary, positions):
    import torch
    if state.model._fix_index >= 2:
        assert state.tiered_copy_passed, 'Real tier transfer gate required before formal use'
    require = legacy.require
    require(len(identities) == len(grids), 'Missing trusted ordered identities')
    raw_sizes = [t*h*w for t,h,w in grids]
    merged_sizes = [n//4 for n in raw_sizes]
    require(all(t == 1 and n % 4 == 0 for (t,h,w),n in zip(grids,raw_sizes)), 'Unsupported image layout')
    require(pixels.shape[0] == positions.shape[0] == sum(raw_sizes), 'Raw patch/position mismatch')
    require(len(rotary) == 2 and all(t.shape[0] == sum(raw_sizes) for t in rotary), 'Rotary layout mismatch')
    keys = [legacy.sha(legacy.canonical(dict(input=identity, grid=grid,
        target_dtype=str(pixels.dtype), model=state.identity))) for identity,grid in zip(identities,grids)]
    first = {}
    for index,key in enumerate(keys):
        first.setdefault(key,index)
    if not cache_eligible(grids):
        # Do not seed nine-image entries from another native numerical shape.
        output = original(pixels, cu_seqlens=cu, rotary_pos_emb=rotary, pos_embeds=positions)
        return output, dict(image_slots=len(keys), distinct_images=len(first), ordered_key_sha256=keys,
            grids=grids, historical_hit_slots=0, historical_hit_distinct=0,
            within_request_duplicate_slots=len(keys)-len(first), within_request_deduplicated_miss_slots=0,
            encoded_distinct_misses=len(first), native_encoded_image_slots=len(keys),
            padding_image_slots=0, native_vision_forward_calls=1, h2d_feature_bytes=0,
            d2h_feature_bytes=0, evictions=0, rgb_identity_bytes=sum(i['rgb_bytes'] for i in identities),
            output_features=legacy.describe_features(output), cache_eligible=False,
            assembly='unchanged_native_non9_or_other_grid_no_cache_population')
    tier_before = state.lru.snapshot()
    hits = state.lru.lookup(keys)
    missing = [key for key in first if key not in hits]
    before_evictions = state.lru.evictions
    gpu_values = {}
    h2d = d2h = 0
    for key,features in hits.items():
        require(all(t.device == pixels.device and t.dtype == pixels.dtype for t in features), 'Invalid GPU-hot feature storage')
        gpu_values[key] = features
    native_full = None
    padded_indices = []
    if missing:
        real_indices = [first[key] for key in missing]
        padded_indices = padding_plan(real_indices)
        if len(missing) == len(keys):
            encoded = original(pixels, cu_seqlens=cu, rotary_pos_emb=rotary, pos_embeds=positions)
            native_full = encoded
        else:
            raw_parts = torch.split(pixels,raw_sizes)
            position_parts = torch.split(positions,raw_sizes)
            rotary_parts = [torch.split(value,raw_sizes) for value in rotary]
            cumulative=[]
            total=0
            for i in padded_indices:
                total += raw_sizes[i]
                cumulative.append(total)
            encoded = original(torch.cat([raw_parts[i] for i in padded_indices]),
                cu_seqlens=cu.new_tensor(cumulative),
                rotary_pos_emb=tuple(torch.cat([parts[i] for i in padded_indices]) for parts in rotary_parts),
                pos_embeds=torch.cat([position_parts[i] for i in padded_indices]))
        splits = [torch.split(t,[merged_sizes[i] for i in padded_indices]) for t in legacy.flatten_features(encoded)]
        if state.model._fix_index == 1 and not state.tiered_copy_passed:
            assert len(missing) == len(keys) == 9
            _copy_gate(state,splits)
        for index,key in enumerate(missing):
            features = tuple(parts[index] for parts in splits)
            gpu_values[key] = features
            state.lru.put(key,features)
    state.lru.touch_slots(keys)
    tier_after = state.lru.snapshot()
    transfer = {name:tier_after[name]-tier_before[name] for name in state.lru.counters}
    h2d, d2h = transfer['h2d_feature_bytes'], transfer['d2h_feature_bytes']
    if native_full is not None:
        output = native_full
    else:
        arrays = [torch.cat([gpu_values[key][j] for key in keys],dim=0) for j in range(4)]
        output = (arrays[0],arrays[1:])
    return output, dict(image_slots=len(keys),distinct_images=len(first),ordered_key_sha256=keys,grids=grids,
        historical_hit_slots=sum(key in hits for key in keys),historical_hit_distinct=len(hits),
        within_request_duplicate_slots=len(keys)-len(first),
        within_request_deduplicated_miss_slots=sum(key not in hits for key in keys)-len(missing),
        encoded_distinct_misses=len(missing),native_encoded_image_slots=len(padded_indices),
        padding_image_slots=len(padded_indices)-len(missing),native_vision_forward_calls=int(bool(missing)),
        h2d_feature_bytes=h2d,d2h_feature_bytes=d2h,evictions=state.lru.evictions-before_evictions,
        tiered_cache=dict(storage='gpu_hot64_cpu_cold',delta=transfer,after=tier_after,
            gpu_hot_capacity=64,total_capacity=200,individual_owned_image_storage=True),
        rgb_identity_bytes=sum(i['rgb_bytes'] for i in identities),output_features=legacy.describe_features(output),
        cache_eligible=True,assembly='native_full9' if native_full is not None else 'padded_miss_then_original_slot_order_four_features')
