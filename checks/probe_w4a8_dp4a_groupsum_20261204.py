"""Standalone real-weight microbenchmark of zero-point correction by per-group activation sums."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import random
import subprocess
import traceback

from probe_navigation_w4a8_decode_20261204 import ROOT, FUSED, sha, write, distribution


SOURCES = ('probe_w4a8_dp4a_groupsum_20261204.py', 'navigation_w4a8_dp4a_groupsum_20261204.py',
           'probe_navigation_w4a8_decode_20261204.py', 'navigation_w4a8_decode_dp4a_20261204.py',
           'navigation_precision_repair_kernels.py', 'navigation_w4a8_opt_kernels_20261130.py')


def byte_equal(torch, actual, reference):
    return bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()
                and torch.equal(actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)))


def capture(torch, fn, repetitions):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repetitions):
            result = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def measure_projection(reader, layer, projection, eviction, repeats):
    import torch
    import navigation_precision_repair_kernels as original
    import navigation_w4a8_opt_kernels_20261130 as layouts
    import navigation_w4a8_decode_dp4a_20261204 as dp4a
    import navigation_w4a8_dp4a_groupsum_20261204 as grouped

    prefixes = [f'model.language_model.layers.{layer}.{part}' for part in FUSED[projection]]
    qw, s, qz = [torch.cat([reader.get_tensor(f'{p}.{suffix}') for p in prefixes], dim=1).contiguous().cuda()
                 for suffix in ('qweight', 'scales', 'qzeros')]
    prepared = layouts.prepare_weight(qw, s, qz, 'repacked_nk')
    torch.manual_seed(2922026 + layer)
    x = torch.randn((1, prepared.k), dtype=torch.float16, device='cuda')
    base = x.clone()
    funcs = dict(old_packed_mma=lambda: original.precision_linear(x, qw, s, qz, 4, 8),
                 dp4a_bn16=lambda: dp4a.linear(x, prepared, 16),
                 groupsum_bn16=lambda: grouped.linear(x, prepared, 16),
                 groupsum_bn32=lambda: grouped.linear(x, prepared, 32))
    graphs = {name: {n: capture(torch, fn, n) for n in (1, 16)} for name, fn in funcs.items()}
    proofs = {name: {} for name in funcs}
    for pattern in ('random', 'tiny', 'outlier', 'zero', 'independent_random'):
        if pattern == 'zero':
            x.zero_()
        elif pattern == 'tiny':
            x.copy_(base * 1.e-7)
        elif pattern == 'outlier':
            x.copy_(base)
            x[0, 0], x[0, -1] = 1000., -1000.
        elif pattern == 'independent_random':
            x.copy_(torch.randn_like(x))
        else:
            x.copy_(base)
        reference = funcs['old_packed_mma']()
        for name, fn in funcs.items():
            checks = dict(eager=byte_equal(torch, fn(), reference))
            for n, (graph, output) in graphs[name].items():
                graph.replay()
                checks[f'graph{n}'] = byte_equal(torch, output, reference)
            proofs[name][pattern] = checks
    x.copy_(base)
    rng = random.Random(441 + layer + prepared.k)
    timings = {name: {} for name in funcs}
    for mode, n in (('cold_graph', 1), ('warm_graph', 16)):
        samples = {name: [] for name in funcs
                   if all(all(checks.values()) for checks in proofs[name].values())}
        for repeat in range(repeats):
            order = list(samples)
            rng.shuffle(order)
            for name in order:
                graph = graphs[name][n][0]
                if mode == 'cold_graph':
                    eviction.fill_(repeat % 251)
                else:
                    graph.replay()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) / n)
        for name, numbers in samples.items():
            timings[name][mode] = distribution(numbers)
    return dict(layer=layer, projection=projection, k=prepared.k, n=prepared.n,
                exactness_against_frozen_mma=proofs, timing=timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm', choices=['awq', 'gptq'], default='awq')
    p.add_argument('--layer', type=int, default=0)
    p.add_argument('--output', type=Path)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    assert 0 <= args.layer < 36
    sources = {name: sha(ROOT/'checks'/name) for name in SOURCES}
    if not args.execute:
        print(json.dumps(dict(gpu_started=False, sources=sources)))
        return
    import fcntl
    import torch
    from safetensors import safe_open

    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as stack:
        for lock in ('tmp/navigation_repair_gpu.lock', 'logs/navigation_latency_study_20261120.lock'):
            fcntl.flock(stack.enter_context((ROOT/lock).open('a+')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                           '--format=csv,noheader'], text=True).strip()
        assert not occupied, occupied
        out.mkdir(parents=True)
        spec = json.loads((ROOT/'setup/navigation-precision-20261110.json').read_bytes())['groups'][args.algorithm+'_w4a8']
        weights = ROOT/spec['model']/'model.safetensors'
        model_sha = sha(weights)
        assert model_sha == json.loads((weights.parent/'conversion_audit.json').read_bytes())['sha256']
        result = dict(status='running', algorithm=args.algorithm, layer=args.layer, source_sha256=sources,
                      model_weights_sha256=model_sha, repetitions=20, warm_graph_repeats=16, eviction_mib=96,
                      gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, projection_results=[])
        write(out/'result.json', result)
        try:
            rng = torch.empty(96*1024*1024, dtype=torch.uint8, device='cuda')
            with safe_open(str(weights), framework='pt', device='cpu') as reader, torch.inference_mode():
                for projection in FUSED:
                    row = measure_projection(reader, args.layer, projection, rng, 20)
                    result['projection_results'].append(row)
                    write(out/'result.json', result)
                    gc.collect()
                    torch.cuda.empty_cache()
            assert all(sha(ROOT/'checks'/name) == digest for name, digest in sources.items())
            result['status'] = 'complete'
            write(out/'result.json', result)
        except BaseException:
            result.update(status='failed', traceback=traceback.format_exc())
            write(out/'result.json', result)
            raise


if __name__ == '__main__':
    main()
