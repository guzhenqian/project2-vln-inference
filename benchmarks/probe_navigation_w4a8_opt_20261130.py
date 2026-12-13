"""Isolated, same-recipe W4A8 kernel screen and held-out confirmation."""
import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
FUSED = {'qkv': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
         'o': ['self_attn.o_proj'], 'gate_up': ['mlp.gate_proj', 'mlp.up_proj'],
         'down': ['mlp.down_proj']}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write(path, obj):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--algorithm', choices=['awq','gptq'], default='awq')
    p.add_argument('--selection', type=Path)
    p.add_argument('--layouts', nargs='+', default=['packed','expanded_kn','expanded_nk','repacked_nk'])
    p.add_argument('--rows', nargs='+', type=int, default=[701,2815])
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--confirm-repeats', type=int, default=20)
    p.add_argument('--profile-only', action='store_true')
    args = p.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    out.mkdir(parents=True)
    locks=[]
    for lockpath in (ROOT/'logs/navigation_latency_study_20261120.lock', Path('/tmp/navigation_repair_gpu.lock')):
        f=lockpath.open('a+')
        fcntl.flock(f.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(f)
    import torch
    from safetensors import safe_open
    import navigation_precision_repair_kernels as old
    import navigation_w4a16_repair_kernels as native
    import navigation_w4a8_opt_kernels_20261130 as new
    torch.backends.cuda.matmul.allow_tf32=False
    spec=json.loads((ROOT/'setup/navigation-precision-20261110.json').read_text())['groups'][args.algorithm+'_w4a8']
    model=ROOT/spec['model']/'model.safetensors'
    weights_sha=sha(model)
    kernel_sha=sha(ROOT/'checks/navigation_w4a8_opt_kernels_20261130.py')
    result=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
        algorithm=args.algorithm, model_weights_sha256=weights_sha,kernel_sha256=kernel_sha,
        source_sha256=sha(Path(__file__)),scope='Real frozen weights, synthetic activations; no navigation quality claim',
        gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,rows=args.rows,
        search=[],selection=[],confirmation=[],numeric_validation=[])
    write(out/'result.json',result)
    def load(reader, layer, projection):
        prefixes=[f'model.language_model.layers.{layer}.{part}' for part in FUSED[projection]]
        return [torch.cat([reader.get_tensor(prefix+'.'+suffix) for prefix in prefixes],dim=1).contiguous().cuda()
                for suffix in ('qweight','scales','qzeros')]
    def timed(fn,repeats):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        values=[]
        for _ in range(repeats):
            b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            b.record(); y=fn(); e.record(); e.synchronize()
            values.append(b.elapsed_time(e))
            del y
        return dict(p50_ms=statistics.median(values),samples_ms=values)
    def error(y,ref):
        delta=y.float()-ref.float()
        value=float(delta.norm()/ref.float().norm().clamp_min(1.e-8))
        if not torch.isfinite(y).all() or value>0.001:
            raise AssertionError(f'Numerical gate failed: {value}')
        return dict(relative_l2=value,max_abs=float(delta.abs().max()),exact=torch.equal(y,ref))
    try:
        native_table=ROOT/f'logs/navigation_repair_20261112/initial_sequence_v1/w4_screens/{args.algorithm}_w4a16/service/repair_execution_audit.json'
        native.load_launch_table(native_table,args.algorithm,weights_sha)
        with safe_open(str(model),framework='pt',device='cpu') as reader, torch.inference_mode():
            for projection in FUSED:
                qw,s,qz=load(reader,0,projection)
                native.prepare_projection(qw,s,qz)
                del qw,s,qz
            result['w4a16_table']=native.freeze(args.algorithm,weights_sha)
            prescribed=json.loads(args.selection.read_text())['shapes'] if args.selection else None
            for projection in FUSED:
                qw,s,qz=load(reader,0,projection)
                k,n=qw.shape[0],s.shape[1]
                prepared={name:new.prepare_weight(qw,s,qz,name) for name in args.layouts}
                selected={}
                screens=[]
                for m in args.rows:
                    torch.manual_seed(20261130+m)
                    x=torch.randn((m,k),device='cuda',dtype=torch.float16)
                    reference=old.precision_linear(x,qw,s,qz,4,8)
                    baseline=timed(lambda:old.precision_linear(x,qw,s,qz,4,8),args.repeats)
                    w4=timed(lambda:native.precision_linear(x,qw,s,qz),args.repeats)
                    candidates=[]
                    choices=([r['config'] for r in prescribed if r['m']==m and r['k']==k and r['n']==n]
                             if prescribed else [dict(c,representation=layout) for layout in args.layouts for c in new.candidate_configs()])
                    assert choices
                    for cfg in choices:
                        cfg=dict(cfg); layout=cfg.pop('representation')
                        try:
                            y=new.linear(x,prepared[layout],cfg)
                            numeric=error(y,reference)
                            timing=timed(lambda:new.linear(x,prepared[layout],cfg),args.repeats)
                            row=dict(config=dict(cfg,representation=layout),numeric=numeric,timing=timing,
                                additional_resident_bytes=prepared[layout].additional_resident_bytes)
                            del y
                        except Exception as exc:
                            if 'CUDA' in str(exc) or 'device-side' in str(exc): raise
                            row=dict(config=dict(cfg,representation=layout),error=repr(exc))
                        candidates.append(row)
                    record=dict(projection=projection,m=m,k=k,n=n,old_w4a8=baseline,w4a16=w4,candidates=candidates)
                    screens.append(record);result['search'].append(record)
                    write(out/'result.json',result)
                    good=[c for c in candidates if 'timing' in c]
                    assert good
                    fastest=min(good,key=lambda c:c['timing']['p50_ms'])
                    print(json.dumps(dict(stage='screen',projection=projection,m=m,old=baseline['p50_ms'],w4a16=w4['p50_ms'],best=fastest)),flush=True)
                    del x,reference
                # Select one physical layout across both measured M values.
                scores={}
                for layout in args.layouts:
                    best=[]
                    for screen in screens:
                        good=[c for c in screen['candidates'] if 'timing' in c and c['config']['representation']==layout]
                        if not good: break
                        best.append(min(good,key=lambda c:c['timing']['p50_ms']))
                    if len(best)==len(screens):
                        scores[layout]=dict(rows=best,score=statistics.mean(c['timing']['p50_ms']/r['old_w4a8']['p50_ms'] for c,r in zip(best,screens)),
                                            bytes=prepared[layout].additional_resident_bytes)
                best_score=min(v['score'] for v in scores.values())
                eligible=[name for name,v in scores.items() if v['score']<=1.05*best_score]
                layout=min(eligible,key=lambda name:(scores[name]['bytes'],scores[name]['score']))
                for screen,choice in zip(screens,scores[layout]['rows']):
                    selected[screen['m']]=choice['config']
                    result['selection'].append(dict(projection=projection,m=screen['m'],k=k,n=n,config=choice['config']))
                # Held-out seed and interleaved arm order, outside selection samples.
                for m,config in selected.items():
                    cfg=dict(config);cfg.pop('representation')
                    torch.manual_seed(61+m)
                    x=torch.randn((m,k),device='cuda',dtype=torch.float16)
                    funcs={'w4a16':lambda:native.precision_linear(x,qw,s,qz),
                           'old_w4a8':lambda:old.precision_linear(x,qw,s,qz,4,8),
                           'candidate':lambda:new.linear(x,prepared[layout],cfg)}
                    for fn in funcs.values(): timed(fn,2)
                    values={name:[] for name in funcs}
                    rng=random.Random(61+m)
                    for _ in range(args.confirm_repeats):
                        names=list(funcs);rng.shuffle(names)
                        for name in names:
                            b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            b.record();y=funcs[name]();e.record();e.synchronize()
                            values[name].append(b.elapsed_time(e));del y
                    y=funcs['candidate']();reference=funcs['old_w4a8']()
                    numeric=error(y,reference)
                    a,asc=new.quantize_activations(x)
                    components=dict(activation_quantization=timed(lambda:new.quantize_activations(x),args.confirm_repeats),
                        candidate_gemm=timed(lambda:new.linear_from_quantized(a,asc,prepared[layout],cfg),args.confirm_repeats))
                    item=dict(projection=projection,m=m,k=k,n=n,config=config,numeric=numeric,components=components,
                        timings={name:dict(p50_ms=statistics.median(v),samples_ms=v) for name,v in values.items()})
                    result['confirmation'].append(item)
                    print(json.dumps(dict(stage='confirm',projection=projection,m=m,config=config,p50={name:statistics.median(v) for name,v in values.items()})),flush=True)
                    del x,y,reference,a,asc
                del qw,s,qz,prepared
                gc.collect();torch.cuda.empty_cache();write(out/'result.json',result)
            # Independent layers and boundary lengths on selected same-recipe kernels.
            for layer in (0,18,35):
                for projection in FUSED:
                    qw,s,qz=load(reader,layer,projection)
                    k,n=qw.shape[0],s.shape[1]
                    choices=[r for r in result['selection'] if r['k']==k and r['n']==n]
                    layout=choices[0]['config']['representation']
                    prepared=new.prepare_weight(qw,s,qz,layout)
                    for m in (17,701,2815,3072):
                        choice=min(choices,key=lambda r:abs(r['m']-m));cfg=dict(choice['config']);cfg.pop('representation')
                        torch.manual_seed(271+layer+m)
                        x=torch.randn((m,k),device='cuda',dtype=torch.float16)
                        y=new.linear(x,prepared,cfg);ref=old.precision_linear(x,qw,s,qz,4,8)
                        numeric=error(y,ref)
                        result['numeric_validation'].append(dict(layer=layer,projection=projection,m=m,**numeric))
                        del x,y,ref
                    del qw,s,qz,prepared
                    gc.collect();torch.cuda.empty_cache()
            result['status']='complete'
            result['finished_utc']=datetime.now(timezone.utc).isoformat()
            write(out/'result.json',result)
            write(out/'selection.json',dict(algorithm=args.algorithm,model_weights_sha256=weights_sha,kernel_sha256=kernel_sha,
                shapes=result['selection'],source=str(out.relative_to(ROOT))+'/result.json',same_quantization_recipe=True))
    except BaseException as exc:
        result.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        write(out/'result.json',result)
        raise

if __name__=='__main__':
    main()
