"""Compare exact packed-byte Decode candidates with the accepted GM BN16 kernel."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import random
import subprocess
import traceback

from probe_navigation_w4a8_decode_20261204 import ROOT, FUSED, sha, write, distribution
from probe_w4a8_dp4a_groupsum_20261204 import capture, byte_equal


SOURCES = ('probe_w4a8_gm_unpack_v2_next_20261204.py', 'navigation_w4a8_gm_byte_unpack_v2_next_20261204.py',
           'probe_w4a8_dp4a_groupsum_20261204.py', 'probe_navigation_w4a8_decode_20261204.py',
           'navigation_w4a8_decode_groupmajor_20261204.py', 'navigation_w4a8_decode_dp4a_20261204.py',
           'navigation_precision_repair_kernels.py','navigation_w4a8_opt_kernels_20261130.py')


def pure_cpu_check():
    rng = random.Random(6073)
    for zero in range(16):
        for _ in range(512):
            w = [rng.randrange(16) for _ in range(8)]
            word = sum(v << ((j%4)*8 + (j//4)*4) for j,v in enumerate(w))
            decoded = []
            for shift in (0,4):
                packed = (((word >> shift) & 0x0f0f0f0f) | 0x80808080) - zero * 0x01010101
                packed ^= 0x80808080
                decoded.extend(((packed >> (8*j)) & 255) for j in range(4))
            assert decoded == [(v-zero) & 255 for v in w]


def trial(reader, algorithm, layer, projection, eviction):
    import torch
    import navigation_w4a8_opt_kernels_20261130 as layouts
    import navigation_w4a8_decode_groupmajor_20261204 as current
    import navigation_w4a8_gm_byte_unpack_v2_next_20261204 as new

    prefixes = [f'model.language_model.layers.{layer}.{part}' for part in FUSED[projection]]
    qw, s, qz = [torch.cat([reader.get_tensor(f'{p}.{suffix}') for p in prefixes],dim=1).contiguous().cuda()
                 for suffix in ('qweight','scales','qzeros')]
    gm = current.prepare_groupmajor(layouts.prepare_weight(qw,s,qz,'repacked_nk'))
    plain, tiled = new.prepare(gm), new.prepare(gm,16)
    torch.manual_seed(129 + layer)
    x = torch.randn((1,gm.k),dtype=torch.float16,device='cuda')
    base = x.clone()
    functions = {'gm16': lambda: current.linear(x,gm,16),
                 'byte16': lambda: new.linear(x,plain,16), 'byte32': lambda: new.linear(x,plain,32),
                 'tiled_byte16': lambda: new.linear(x,tiled,16), 'tiled_byte32': lambda: new.linear(x,tiled,32)}
    graphs = {name:{n:capture(torch,fn,n) for n in (1,16)} for name,fn in functions.items()}
    proofs = {name:{} for name in functions}
    for pattern in ('random','zero','tiny','outlier','independent_random'):
        if pattern == 'random':
            x.copy_(base)
        elif pattern == 'zero':
            x.zero_()
        elif pattern == 'tiny':
            x.copy_(base*1.e-7)
        elif pattern == 'outlier':
            x.copy_(base)
            x[0,0], x[0,-1] = -1000., 1000.
        else:
            x.copy_(torch.randn_like(x))
        ref = functions['gm16']()
        for name,fn in functions.items():
            tests = [byte_equal(torch,fn(),ref)]
            for graph,out in graphs[name].values():
                graph.replay()
                tests.append(byte_equal(torch,out,ref))
            proofs[name][pattern] = all(tests)
    x.copy_(base)
    rng = random.Random(812 + gm.k + layer)
    timing = {name:{} for name in functions}
    for mode,n in (('cold_graph',1),('warm_graph',16)):
        samples = {name:[] for name in functions if all(proofs[name].values())}
        for repeat in range(30):
            order = list(samples)
            rng.shuffle(order)
            for name in order:
                graph = graphs[name][n][0]
                if mode == 'cold_graph':
                    eviction.fill_(repeat)
                else:
                    graph.replay()
                begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples[name].append(begin.elapsed_time(end)/n)
        for name,values in samples.items():
            timing[name][mode] = distribution(values)
    return dict(projection=projection, k=gm.k, n=gm.n, bitwise_vs_gm=proofs, timing=timing)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm',choices=['awq','gptq'],default='awq')
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--output',type=Path)
    p.add_argument('--execute',action='store_true')
    args = p.parse_args()
    assert 0 <= args.layer < 36
    pure_cpu_check()
    hashes = {f:sha(ROOT/'checks'/f) for f in SOURCES}
    if not args.execute:
        print('Passed CPU signed-byte identity on 8192 random words across all 16 zero points.')
        return
    import fcntl
    import torch
    from safetensors import safe_open
    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs/navigation_w4a8_next_20261204') and not out.exists()
    with ExitStack() as stack:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            fcntl.flock(stack.enter_context((ROOT/name).open('a+')), fcntl.LOCK_EX|fcntl.LOCK_NB)
        occupied = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not occupied, occupied
        spec = json.loads((ROOT/'setup/navigation-precision-20261110.json').read_bytes())['groups'][args.algorithm+'_w4a8']
        weights = ROOT/spec['model']/'model.safetensors'
        digest = sha(weights)
        assert digest == json.loads((weights.parent/'conversion_audit.json').read_bytes())['sha256']
        out.mkdir(parents=True)
        result = dict(status='running',source_sha256=hashes,algorithm=args.algorithm,layer=args.layer,
                      model_weights_sha256=digest,gpu=torch.cuda.get_device_name(),
                      timing='30 randomized rounds per arm; warm 16 replays; cold after touching 96 MiB; times in ms',
                      projection_results=[])
        write(out/'result.json',result)
        try:
            eviction = torch.empty(96*1024*1024,device='cuda',dtype=torch.uint8)
            with safe_open(str(weights),framework='pt',device='cpu') as reader, torch.inference_mode():
                for projection in FUSED:
                    result['projection_results'].append(trial(reader,args.algorithm,args.layer,projection,eviction))
                    write(out/'result.json',result)
                    gc.collect()
                    torch.cuda.empty_cache()
            assert all(sha(ROOT/'checks'/f)==h for f,h in hashes.items())
            result['status'] = 'complete'
        except BaseException:
            result.update(status='failed',traceback=traceback.format_exc())
            raise
        finally:
            write(out/'result.json',result)


if __name__ == '__main__':
    main()
