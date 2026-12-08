"""Independent minimum-six padded visual batches; admission requires strict feature bytes."""
import navigation_latency_vision_cpu_cache_v2_20261120 as legacy

PAD_BUCKETS = (6, 8, 9)
NATIVE_GRID = (1, 30, 40)


def padding_plan(indices):
    """First entries are genuine misses; remaining entries repeat those images."""
    indices = list(indices)
    legacy.require(1 <= len(indices) <= 9, 'Expected one to nine distinct misses')
    target = next(n for n in PAD_BUCKETS if n >= len(indices))
    return indices + [indices[i % len(indices)] for i in range(target-len(indices))]


def cache_eligible(grids):
    return len(grids) == 9 and all(tuple(grid) == NATIVE_GRID for grid in grids)


def cached_visual(original, state, grids, identities, pixels, cu, rotary, positions):
    import torch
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
    hits = state.lru.lookup(keys)
    missing = [key for key in first if key not in hits]
    before_evictions = state.lru.evictions
    gpu_values = {}
    h2d = d2h = 0
    for key,features in hits.items():
        require(all(t.device.type == 'cpu' and t.dtype == pixels.dtype for t in features), 'Invalid cached storage')
        gpu_values[key] = tuple(t.to(device=pixels.device, non_blocking=False) for t in features)
        h2d += legacy.feature_bytes(features)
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
        for index,key in enumerate(missing):
            features = tuple(parts[index] for parts in splits)
            gpu_values[key] = features
            cpu = tuple(t.detach().to(device='cpu', non_blocking=False).contiguous() for t in features)
            d2h += legacy.feature_bytes(cpu)
            state.lru.put(key,cpu)
    state.lru.touch_slots(keys)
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
        rgb_identity_bytes=sum(i['rgb_bytes'] for i in identities),output_features=legacy.describe_features(output),
        cache_eligible=True,assembly='native_full9' if native_full is not None else 'padded_miss_then_original_slot_order_four_features')
