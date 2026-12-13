"""Screen exact gate/up projection + SiLU on two W4 weight sets and held-out layers."""
import argparse
from contextlib import ExitStack
from functools import partial
import fcntl
from pathlib import Path
import random
import statistics
import subprocess

from navigation_stage2_common import GROUPS, ROOT, digest, read, write


def screen(method):
    import torch
    from safetensors import safe_open
    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
    from triton.runtime.errors import OutOfResources
    import navigation_w4a16_repair_kernels as repair
    from navigation_w4a16_latency_kernel_20261205 import materialize_kn
    from navigation_w4a16_fused_gate_20261205 import interleave, run
    from probe_w4a16_latency_kernel_20261205 import HISTORY, NATIVE
    table=read(NATIVE/HISTORY[method]/'service'/'repair_execution_audit.json')['frozen_launch_table']
    path=ROOT/GROUPS[method]['model']/'model.safetensors'
    assert digest(path)==table['model_weights_sha256']
    configs=((64,64,4,2),(64,128,4,2),(64,128,8,2),(128,128,8,2),(128,256,8,2),(32,128,4,2))
    rng=random.Random(7)
    torch.manual_seed(7)
    selected=[]
    records=[]
    with safe_open(str(path),framework='pt',device='cpu') as tensors,torch.inference_mode():
        for layer,m in ((0,2815),(18,2825),(18,2810)):
            def weight(field):
                return torch.cat([tensors.get_tensor(f'model.language_model.layers.{layer}.mlp.{p}_proj.{field}')
                                  for p in ('gate','up')],dim=1).contiguous().cuda()
            qw,s,z=map(weight,('qweight','scales','qzeros'))
            x=torch.randn((m,2560),dtype=torch.float16,device='cuda')*.1
            orig_cfg=next(r for r in table['shapes'] if (r['k'],r['n'])==(2560,19456))['configs']['2815']
            cfg=repair._config_from_kwargs(orig_cfg)
            def reference():
                gu=repair._launch(x,qw,s,z,repair._generic_jit,cfg)
                return silu_and_mul(gu,out=gu[:,:9728])
            expected=reference()
            dense=materialize_kn(qw,s,z)
            variants={'native':reference}
            layouts={}
            specs={}
            for kind in ('w4','fp16'):
                for layout in ('original','interleaved'):
                    for conf in configs:
                        key=kind+'_'+layout+'_'+'_'.join(map(str,conf))
                        if layer and key not in selected:
                            continue
                        bm,bn,warps,stages=conf
                        route=(kind,layout,bn)
                        if route not in layouts:
                            if layout=='interleaved':
                                w=interleave(qw,bn//16) if kind=='w4' else interleave(dense,bn//2)
                                layouts[route]=(w,interleave(s,bn//2),interleave(z,bn//16))
                            else:
                                layouts[route]=(qw if kind=='w4' else dense,s,z)
                        variants[key]=partial(run,x,*layouts[route],conf,
                                              interleaved=layout=='interleaved',packed=kind=='w4')
                        specs[key]=(kind,layout,conf)
            equal={}
            error={}
            failures={}
            for key,fn in list(variants.items()):
                try:
                    actual=fn()
                    equal[key]=torch.equal(actual.contiguous().view(torch.int16),expected.contiguous().view(torch.int16))
                    if not equal[key]:
                        # Avoid transient whole-matrix FP32 copies while retaining
                        # evidence for a faster, slightly different rounding path.
                        sa=ss=maximum=0.
                        changed=0
                        for j in range(0,m,96):
                            ref=expected[j:j+96].float()
                            delta=actual[j:j+96].float()-ref
                            sa+=float(delta.square().sum())
                            ss+=float(ref.square().sum())
                            maximum=max(maximum,float(delta.abs().max()))
                            changed+=int(delta.count_nonzero())
                        error[key]=dict(changed=changed,max_abs=maximum,relative_l2=(sa/ss)**.5)
                    del actual
                except OutOfResources as resource_error:
                    failures[key]=str(resource_error)
                    del variants[key]
            samples={k:[] for k in variants}
            keys=list(variants)
            for _ in range(8):
                rng.shuffle(keys)
                for key in keys:
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    variants[key]()
                    variants[key]()
                    b.record()
                    b.synchronize()
                    samples[key].append(a.elapsed_time(b)/2)
            median={k:statistics.median(v) for k,v in samples.items()}
            if not layer:
                selected=[]
                for kind in ('w4','fp16'):
                    valid=[k for k in specs if k in median and equal[k] and specs[k][0]==kind]
                    selected+=sorted(valid,key=median.get)[:3]
                    nearby=[k for k in error if specs[k][0]==kind and error[k]['relative_l2']<1e-3
                            and median[k]<.9*median['native']]
                    selected+=sorted(nearby,key=median.get)[:1]
            records.append(dict(layer=layer,m=m,weight_sha256=table['model_weights_sha256'],config=specs,exact=equal,
                                error=error,rejected=failures,samples_ms=samples,median_ms=median,frozen_shortlist=selected))
            print(method,layer,m,'reference',round(median['native'],3),
                  [(k,round(median[k],3),equal[k]) for k in selected],flush=True)
            del variants,layouts,expected,dense
    return records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as stack:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            handle=stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        results={}
        for method in ('awq','gptq'):
            results[method]=screen(method)
            write(out/(method+'.json'),results[method])
        write(out/'result.json',dict(status='complete',methods=results,
              sources={p:digest(ROOT/'checks'/p) for p in ('navigation_w4a16_fused_gate_20261205.py',Path(__file__).name)}))


if __name__=='__main__':
    main()
