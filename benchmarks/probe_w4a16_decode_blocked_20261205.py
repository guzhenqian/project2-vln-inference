"""Real quantized weights, CUDA Graph single-row replay with cold and warm L2."""
import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
import random
import statistics
import subprocess
import traceback

from navigation_stage2_common import ROOT, GROUPS, read, write, digest
from probe_w4a16_latency_kernel_20261205 import LAYERS, NATIVE, HISTORY


CONFIGS=((16,32,1,1),(16,64,1,1),(16,128,1,1),(16,128,2,1),
         (32,32,1,1),(32,64,2,1),(32,128,2,1),(32,128,4,2),
         (64,64,2,1),(64,128,4,2),(128,128,4,2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--groups',nargs='+',choices=['awq','gptq'],default=['awq','gptq'])
    parser.add_argument('--layer',type=int,default=0)
    args=parser.parse_args()
    out=(ROOT/args.output).resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as stack:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            fcntl.flock(stack.enter_context((ROOT/name).open('a+')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        write(out/'protocol.json',dict(layer=args.layer,configs=CONFIGS,groups=args.groups,
            scope='Compare graph replays on real frozen W4 data, eight seeded FP16 activation vectors per projection. 96 MiB out-of-interval flush for cold trials, randomized order, warm and cold reported separately.',
            sources={n:digest(ROOT/'checks'/n) for n in ('probe_w4a16_decode_blocked_20261205.py','navigation_w4a16_decode_blocked_20261205.py')}))
        try:
            measure(args,out)
        except BaseException:
            write(out/'failure.json',dict(traceback=traceback.format_exc()))
            raise


def measure(args,out):
    import torch
    from safetensors import safe_open
    import navigation_w4a16_repair_kernels as old
    import navigation_w4a16_decode_blocked_20261205 as new
    torch.manual_seed(7)
    torch.set_num_threads(4)
    rng=random.Random(7)
    flush=torch.zeros(96*1024*1024,device='cuda',dtype=torch.uint8)
    results=[]
    with torch.inference_mode():
        for group in args.groups:
            table=read(NATIVE/HISTORY[group]/'service/repair_execution_audit.json')['frozen_launch_table']
            path=ROOT/GROUPS[group]['model']/'model.safetensors'
            with safe_open(str(path),framework='pt',device='cpu') as reader:
                for label,parts in LAYERS.items():
                    qw,s,z=[torch.cat([reader.get_tensor(f'model.language_model.layers.{args.layer}.{part}.{suffix}')
                                       for part in parts],dim=1).cuda() for suffix in ('qweight','scales','qzeros')]
                    k,n=qw.shape[0],s.shape[1]
                    cfg=next(r for r in table['shapes'] if (r['k'],r['n'])==(k,n))['configs']['1']
                    x=torch.randn(1,k,device='cuda',dtype=torch.float16)*.1
                    baseline=partial(old._launch,x,qw,s,z,old._native_jit,old._config_from_kwargs(cfg))
                    fns={'baseline':baseline}
                    for bn in sorted({c[0] for c in CONFIGS}):
                        blocked=new.repack(qw,bn)
                        assert torch.equal(blocked.permute(1,0,2).reshape_as(qw),qw)
                        for conf in (c for c in CONFIGS if c[0]==bn):
                            for is_blocked in (True,False):
                                name=('blocked' if is_blocked else 'plain')+'_'+'_'.join(map(str,conf))
                                fns[name]=partial(new.run,x,blocked if is_blocked else qw,s,z,*conf)
                    refs=[]
                    exact_counts={}
                    max_abs={}
                    first=x.clone()
                    vectors=torch.randn(7,k,device='cuda',dtype=torch.float16)*.1
                    with torch.inference_mode():
                        for inp in [first,*vectors]:
                            x.copy_(inp)
                            expected=baseline()
                            for name,fn in fns.items():
                                actual=fn()
                                exact_counts[name]=exact_counts.get(name,0)+int(torch.equal(expected,actual))
                                max_abs[name]=max(max_abs.get(name,0),float((expected.float()-actual.float()).abs().max()))
                        x.copy_(first)
                    graphs={}; ts={}; values={}
                    for name,fn in fns.items():
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            val=fn()
                        graphs[name]=g;values[name]=val
                        ts[name]=dict(cold=[],warm=[])
                    for i in range(18):
                        names=list(graphs); rng.shuffle(names)
                        for name in names:
                            graph=graphs[name]
                            flush.add_(1)
                            a,b,c=(torch.cuda.Event(enable_timing=True) for _ in range(3))
                            a.record();graph.replay();b.record()
                            for j in range(10): graph.replay()
                            c.record();c.synchronize()
                            ts[name]['cold'].append(1000*a.elapsed_time(b))
                            ts[name]['warm'].append(100*b.elapsed_time(c))
                    row=dict(group=group,projection=label,layer=args.layer,k=k,n=n,candidates={name:
                        dict(bitwise_equal_vectors=exact_counts[name],n_vectors=8,max_abs=max_abs[name],
                             cold_median_us=statistics.median(v['cold']),warm_median_us=statistics.median(v['warm']),
                             cold_us=v['cold'],warm_us=v['warm']) for name,v in ts.items()})
                    results.append(row)
                    write(out/'measurements.json',results,exclusive=False)
                    print(group,label,'base cold',round(row['candidates']['baseline']['cold_median_us'],2),'exact contenders',
                          sorted((round(c['cold_median_us'],2),name) for name,c in row['candidates'].items()
                                 if c['bitwise_equal_vectors']==8)[:4],flush=True)
                    del graphs,fns,values,g,val,graph,blocked,baseline,qw,z,s
    write(out/'result.json',dict(status='complete',measurements=results))


if __name__=='__main__':
    main()
