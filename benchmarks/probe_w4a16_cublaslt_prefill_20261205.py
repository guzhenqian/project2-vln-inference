"""Screen exact dense FP16/cuBLASLt implementations for long W4A16 Prefill."""
import argparse
from contextlib import ExitStack
import ctypes as C
import fcntl
from functools import partial
from pathlib import Path
import random
import statistics
import subprocess
import sysconfig

from navigation_stage2_common import GROUPS, ROOT, digest, read, write
from probe_w4a16_centered_prefill_20261205 import PARTS


def load_lib(out):
    nv = Path(sysconfig.get_paths()['purelib'])/'nvidia/cublas'
    cpp = ROOT/'checks/w4a16_cublaslt_plan_20261205.cpp'
    so = out/'cublaslt.so'
    subprocess.run(['g++','-O2','-std=c++17','-fPIC','-shared',str(cpp),'-I'+str(nv/'include'),
                    '-I/usr/local/cuda/include','-L'+str(nv/'lib'),'-l:libcublasLt.so.12',
                    '-Wl,-rpath,'+str(nv/'lib'),'-o',str(so)],check=True)
    lib = C.CDLL(str(so))
    ptr, num, size = C.c_void_p, C.c_int, C.c_size_t
    lib.plan_create.argtypes = [C.POINTER(ptr),C.POINTER(num),num,num,num,num,size]
    lib.plan_choice.argtypes = [ptr,num,C.POINTER(num),C.POINTER(size)]
    lib.plan_run.argtypes = [ptr,num,ptr,ptr,ptr,ptr,size,ptr]
    lib.plan_destroy.argtypes = [ptr]
    lib.plan_destroy.restype = None
    return lib


def timed(fn, iters):
    import torch
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)/iters


def bench(method, lib, work, out, seed):
    import torch
    from safetensors import safe_open
    import navigation_w4a16_repair_kernels as base
    from navigation_w4a16_latency_kernel_20261205 import materialize_kn
    from probe_w4a16_latency_kernel_20261205 import HISTORY,NATIVE
    table = read(NATIVE/HISTORY[method]/'service/repair_execution_audit.json')['frozen_launch_table']
    by_shape = {(row['k'],row['n']):row['configs'] for row in table['shapes']}
    path = ROOT/GROUPS[method]['model']/'model.safetensors'
    assert digest(path)==table['model_weights_sha256']
    rng = random.Random(seed)
    rt = torch.cuda.current_stream().cuda_stream
    rows, frozen = [], {}
    with torch.inference_mode(), safe_open(str(path),framework='pt',device='cpu') as weights:
        for layer, m in [(0,2815),(18,2810)]:
            for label, parts in PARTS.items():
                with ExitStack() as cleanup:
                    def load(field):
                        return torch.cat([weights.get_tensor(f'model.language_model.layers.{layer}.{p}.{field}')
                                          for p in parts],dim=1).contiguous().cuda()
                    qw, s, qz = [load(field) for field in ('qweight','scales','qzeros')]
                    wd = materialize_kn(qw,s,qz)
                    k,n = wd.shape
                    wt = wd.T.contiguous()
                    x = torch.randn(m,k,dtype=torch.float16,device='cuda')
                    cfg = base._config_from_kwargs(by_shape[k,n]['2815'])
                    native = partial(base._launch,x,qw,s,qz,base._generic_jit,cfg)
                    ref = native()
                    stats = {}
                    ops = {'native':native}
                    stats['native'] = dict(exact=True)
                    available = {}
                    for pad_m in (m, (m+127)//128*128):
                        padded = pad_m != m
                        input_buffer = x.new_zeros(pad_m,k) if padded else x
                        result = x.new_empty(pad_m,n)
                        for orientation, weight in [('kn',wd),('nk',wt)]:
                            plan, count = C.c_void_p(), C.c_int()
                            rc = lib.plan_create(C.byref(plan),C.byref(count),pad_m,n,k,
                                                 int(orientation=='nk'),work.numel())
                            if rc:
                                raise RuntimeError(f'plan_create {rc}')
                            cleanup.callback(lib.plan_destroy,plan)
                            for index in range(count.value):
                                attrs, space = (C.c_int*5)(), C.c_size_t()
                                if lib.plan_choice(plan,index,attrs,C.byref(space)):
                                    continue
                                key = f'{orientation}_pad{int(padded)}_'+'_'.join(map(str,attrs))
                                if key in available:
                                    continue
                                available[key] = index
                                if layer and key not in frozen[label]:
                                    continue
                                def fn(plan=plan,index=index,weight=weight,ib=input_buffer,y=result,pad=padded):
                                    if pad:
                                        ib[:m].copy_(x)
                                    rc = lib.plan_run(plan,index,weight.data_ptr(),ib.data_ptr(),y.data_ptr(),
                                                      work.data_ptr(),work.numel(),rt)
                                    if rc:
                                        raise RuntimeError(f'plan_run {rc}')
                                    return y[:m]
                                try:
                                    y = fn()
                                except RuntimeError as exc:
                                    stats[key] = dict(rejected=str(exc), exact=False)
                                    continue
                                eq = (y.view(torch.int16)==ref.view(torch.int16))
                                stats[key] = dict(exact=bool(eq.all()), different=int(eq.numel()-eq.sum()),
                                                  max_error=float((y-ref).abs().max()), workspace_bytes=space.value)
                                ops[key] = fn
                    # Short screen followed by randomized interleaving for top exact variants.
                    for key,op in ops.items():
                        op()
                        stats[key]['screen_ms'] = timed(op,3)
                    qualified = sorted([key for key in ops if key!='native' and stats[key]['exact']],
                                       key=lambda key:stats[key]['screen_ms'])
                    shortlisted = qualified[:5]
                    if layer==0:
                        frozen[label] = list(shortlisted)
                    block = ['native',*shortlisted]
                    repeat = {key:[] for key in block}
                    for _ in range(7):
                        rng.shuffle(block)
                        for key in block:
                            repeat[key].append(timed(ops[key],4))
                    for key,times in repeat.items():
                        stats[key].update(samples_ms=times,median_ms=statistics.median(times))
                    summary = sorted((stats[key]['median_ms'],key) for key in repeat)
                    best_ms,best = summary[0]
                    rows.append(dict(layer=layer,m=m,k=k,n=n,projection=label,variants=stats,selected=best,
                                     reduction_pct=100*(1-best_ms/stats['native']['median_ms']),
                                     full36_weight_cache_mib=k*n*2*36/2**20))
                    write(out/f'{method}_measurements.json',rows,exclusive=False)
                    print(method,layer,label,m,len(ops),'exact',len(qualified),'best',summary[:2],flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--methods',nargs='+',choices=('awq','gptq'),default=['awq','gptq'])
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as stack:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            handle = stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                            '--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        import torch
        torch.manual_seed(7)
        work = torch.empty(32*2**20,device='cuda',dtype=torch.uint8)
        lib = load_lib(out)
        meta = dict(weight='W4 group128 dequantized exactly to FP16; activations FP16; FP32 accumulate.',
                    timing='Each padded variant includes copying input rows. Timing uses preallocated output.',
                    validation='Layer0 m2815 screen; layer18 m2810 confirmation only for frozen top-five bit-exact paths.',
                    source_sha256={p:digest(ROOT/'checks'/p) for p in [Path(__file__).name,
                                   'w4a16_cublaslt_plan_20261205.cpp','navigation_w4a16_latency_kernel_20261205.py']})
        write(out/'protocol.json',meta)
        methods = {m:bench(m,lib,work,out,7) for m in args.methods}
        write(out/'result.json',dict(status='complete',methods=methods,**meta))


if __name__=='__main__':
    main()
