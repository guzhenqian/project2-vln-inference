"""Compare repaired W4A16, packed launch tuning and dense execution-cache routes."""
import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
import os
from pathlib import Path
import random
import statistics
import subprocess
import traceback

from navigation_stage2_common import ROOT, GROUPS, read, write, digest


CONFIGS = ((64,64,4,2),(64,128,4,2),(64,128,8,2),(128,128,8,2),
           (128,256,8,2),(32,128,4,2),(64,64,4,3),(128,128,4,3))
LAYERS = {'qkv':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],
          'o':['self_attn.o_proj'], 'gate_up':['mlp.gate_proj','mlp.up_proj'], 'down':['mlp.down_proj']}
NATIVE = ROOT/'logs/navigation_latency_20261120/navigation_native2_v1'
HISTORY = {'awq':'01_awq_w4a16_inprocess2','gptq':'00_gptq_w4a16_inprocess2'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--layers',type=int,nargs='+',default=[0])
    parser.add_argument('--groups',nargs='+',default=['awq','gptq'],choices=['awq','gptq'])
    parser.add_argument('--rows',nargs='+',type=int,default=[2815,701])
    args=parser.parse_args()
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as locks:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            fcntl.flock(locks.enter_context((ROOT/name).open('a+')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        write(out/'protocol.json',dict(pid=os.getpid(), groups=args.groups,layers=args.layers,rows=args.rows,
            configs=CONFIGS,checks=[dict(path=p.name,sha256=digest(p)) for p in
               [Path(__file__),ROOT/'checks/navigation_w4a16_latency_kernel_20261205.py']],
            scope='Hot projection microbenchmark. Packed weights from actual checkpoints. Synthetic FP16 activation seed 7; actual navigation still separately required.',
            metric='Median CUDA event time after warmup; three shuffled orders, five calls per order, individual intervals; no graph or model load in timing.'))
        try:
            measure(args,out)
        except BaseException:
            write(out/'failure.json',dict(traceback=traceback.format_exc()))
            raise


def measure(args,out):
    import torch
    from safetensors import safe_open
    import navigation_w4a16_repair_kernels as repair
    import navigation_w4a16_latency_kernel_20261205 as opt
    torch.set_num_threads(4)
    torch.manual_seed(7)
    rng=random.Random(7)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    with torch.inference_mode():
        for group in args.groups:
            report=NATIVE/HISTORY[group]/'service'
            table=read(report/'repair_execution_audit.json')['frozen_launch_table']
            assert table['algorithm']==group
            path=ROOT/GROUPS[group]['model']/'model.safetensors'
            with safe_open(str(path),framework='pt',device='cpu') as reader:
                for layer in args.layers:
                    for label,parts in LAYERS.items():
                        qw,scale,z=[torch.cat([reader.get_tensor(f'model.language_model.layers.{layer}.{part}.{suf}')
                            for part in parts],dim=1).cuda() for suf in ('qweight','scales','qzeros')]
                        k,n=qw.shape[0],scale.shape[1]
                        base=next(b for b in table['shapes'] if b['k']==k and b['n']==n)
                        dense=opt.materialize_kn(qw,scale,z)
                        transposed=dense.T.contiguous()
                        for m in args.rows:
                            x=torch.randn(m,k,device='cuda',dtype=torch.float16)*.1
                            cfg=repair._config_from_kwargs(base['configs'][str(repair.representative(m))])
                            ref=partial(repair._launch,x,qw,scale,z,repair._generic_jit,cfg)
                            fns={'baseline':ref}
                            for rep,fn in [('packed',partial(opt.tuned_packed,x,qw,scale,z)),('dense',partial(opt.dense_dot,x,dense))]:
                                for conf in CONFIGS:
                                    fns[rep+'_'+'_'.join(map(str,conf))]=partial(fn,*conf)
                            fns['cublas']=partial(torch.nn.functional.linear,x,transposed)
                            expected=ref()
                            variants={}
                            records={}
                            for key,fn in list(fns.items()):
                                try:
                                    actual=fn()
                                    torch.cuda.synchronize()
                                except Exception as error:
                                    if type(error).__name__!='OutOfResources':
                                        raise
                                    variants[key]=dict(rejected=repr(error))
                                    del fns[key]
                                    continue
                                diff=(actual.float()-expected.float())
                                variants[key]=dict(exact=bool(torch.equal(actual,expected)),max_abs=float(diff.abs().max()),
                                    nonidentical_elements=int(torch.count_nonzero(diff)),
                                    relative_l2=float(diff.norm()/expected.float().norm().clamp_min(1.e-8)))
                                records[key]=[]
                                del actual,diff
                            for block in range(3):
                                order=list(fns)
                                rng.shuffle(order)
                                for key in order:
                                    fn=fns[key]
                                    fn();fn()
                                    events=[]
                                    for _ in range(5):
                                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                                        start.record();fn();end.record()
                                        events.append((start,end))
                                    torch.cuda.synchronize()
                                    records[key].extend(a.elapsed_time(b) for a,b in events)
                            for key,ts in records.items():
                                variants[key].update(median_ms=statistics.median(ts),samples_ms=ts)
                            data=dict(group=group,layer=layer,projection=label,rows=m,k=k,n=n,
                                fp16_cache_full36_mib=36*k*n*2/(2**20), variants=variants)
                            rows.append(data)
                            write(out/'measurements.json',rows,exclusive=False)
                            best=sorted((v['median_ms'],key) for key,v in variants.items() if v.get('exact'))
                            print(group,layer,label,m,'baseline',round(variants['baseline']['median_ms'],4),'best',best[:3],flush=True)
                        del dense,transposed,qw,scale,z
    write(out/'result.json',dict(status='complete',torch=torch.__version__,measurements=rows))


if __name__=='__main__':
    main()
