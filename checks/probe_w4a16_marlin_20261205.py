"""Real W4A16 weights: dequantization, dense-output differences and hot/cold Marlin timings."""
import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
from pathlib import Path
import random
import statistics
import subprocess

from navigation_stage2_common import GROUPS, ROOT, digest, read, write
from probe_w4a16_latency_kernel_20261205 import HISTORY, LAYERS, NATIVE


def evaluate(methods,out):
    import torch
    from safetensors import safe_open
    import navigation_w4a16_repair_kernels as base
    import navigation_w4a16_marlin_20261205 as candidate
    candidate.load()
    torch.manual_seed(7)
    rng=random.Random(7)
    rows=[]
    flush=torch.empty(96*2**20//4,device='cuda',dtype=torch.int32)
    for method in methods:
        path=ROOT/GROUPS[method]['model']/'model.safetensors'
        table=read(NATIVE/HISTORY[method]/'service/repair_execution_audit.json')['frozen_launch_table']
        assert table['model_weights_sha256']==digest(path)
        with safe_open(str(path),framework='pt',device='cpu') as weights,torch.inference_mode():
            for layer in (0,18):
                for label,parts in LAYERS.items():
                    def get(field):
                        return torch.cat([weights.get_tensor(f'model.language_model.layers.{layer}.{p}.{field}')
                                          for p in parts],dim=1).contiguous().cuda()
                    qw,s,z=(get(f) for f in ('qweight','scales','qzeros'))
                    k,n=qw.shape[0],s.shape[1]
                    state=candidate.prepare(qw,s,z)
                    one_hot=qw.new_zeros((k//128,k),dtype=torch.float16)
                    gid=torch.arange(k//128,device=qw.device)
                    ix=gid*128+(gid*19+7)%128
                    one_hot[gid,ix]=1
                    shifts=torch.tensor([0,16,4,20,8,24,12,28],device=qw.device,dtype=qw.dtype)
                    raw=((qw[ix,:,None]>>shifts)&15)-((z[...,None]>>shifts)&15)
                    reference_w=raw.reshape_as(s).half()*s
                    effective=candidate.forward(one_hot,state)
                    # Numerically equal signed zero is legitimate for a one-hot matmul.
                    mismatched_w=int((reference_w!=effective).sum())
                    if mismatched_w:
                        raise RuntimeError(f'Packed weight mismatch {method}/{layer}/{label}: {mismatched_w}')
                    configs=next(r['configs'] for r in table['shapes'] if (r['k'],r['n'])==(k,n))
                    for m,typical in [(1,1),(701 if layer==0 else 696,701),(2815 if layer==0 else 2810,2815)]:
                        x=torch.randn(m,k,device=qw.device,dtype=s.dtype)
                        native=partial(base._launch,x,qw,s,z,base._native_jit if m==1 else base._generic_jit,
                                       base._config_from_kwargs(configs[str(typical)]))
                        marlin=partial(candidate.forward,x,state)
                        ref=native()
                        torch.cuda.reset_peak_memory_stats()
                        alloc_before=torch.cuda.memory_allocated()
                        alt=marlin()
                        incremental_peak=torch.cuda.max_memory_allocated()-alloc_before
                        diff=ref.float()-alt.float()
                        errors=dict(max_abs=float(diff.abs().max()),relative_l2=float(diff.norm()/ref.float().norm()),
                                    nonidentical=int((ref.view(torch.int16)!=alt.view(torch.int16)).sum()),
                                    total_elements=ref.numel())
                        fns={'native':native,'marlin':marlin}
                        retained=[]
                        if m==1:
                            for name,fn in list(fns.items()):
                                fn()
                                fn()
                                g=torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g):
                                    value=fn()
                                retained.append((g,value))
                                fns[name]=g.replay
                        samples={a:[] for a in fns}
                        keys=list(fns)
                        for _ in range(12 if m==1 else 7):
                            rng.shuffle(keys)
                            for key in keys:
                                if m==1:
                                    flush.add_(1)
                                loops=1 if m==1 else 4
                                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                                a.record()
                                for _ in range(loops):
                                    fns[key]()
                                b.record()
                                b.synchronize()
                                samples[key].append(a.elapsed_time(b)/loops)
                        md={key:statistics.median(val) for key,val in samples.items()}
                        rows.append(dict(method=method,layer=layer,projection=label,m=m,k=k,n=n,
                                         one_hot_groups=k//128,one_hot_elements=effective.numel(),
                                         dequant_mismatches=mismatched_w,errors=errors,median_ms=md,samples_ms=samples,
                                         repacked_storage_bytes=sum(t.numel()*t.element_size() for t in state[:5]),
                                         torch_allocated_increment_while_computing_output_bytes=incremental_peak,
                                         reduction_pct=100*(1-md['marlin']/md['native'])))
                        write(out/'measurements.json',rows,exclusive=False)
                        print(method,layer,label,m,round(rows[-1]['reduction_pct'],1),errors,flush=True)
    write(out/'result.json',dict(status='complete',measurements=rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--methods',nargs='+',choices=['awq','gptq'],default=['awq','gptq'])
    args=p.parse_args()
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as locks:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            handle=locks.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                            '--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        write(out/'protocol.json',dict(sources={name:digest(ROOT/'checks'/name) for name in
                                       (Path(__file__).name,'navigation_w4a16_marlin_20261205.py')},
                                      groups=args.methods,seed=7,synthetic_activations='standard-normal FP16',
                                      weights='Asymmetric U4 group128 / FP16 activations / FP32 reduction',
                                      one_hot='One real quantized K coordinate per group across every output channel, both layers',
                                      timing='CUDA events, M1 graph replay after 96 MiB L2 flush, M>1 hot repeated launches'))
        evaluate(args.methods,out)


if __name__=='__main__':
    main()
