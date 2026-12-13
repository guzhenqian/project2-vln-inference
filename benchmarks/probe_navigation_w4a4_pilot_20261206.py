"""Offline, real-weight W4A4 projection screen. No navigation results enter selection."""
from contextlib import ExitStack
from collections import Counter
from functools import partial
import fcntl
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import traceback

from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save
from serve_navigation_w4a4_pilot_20261206 import SELECTION, RUN, legacy_binding


LAYERS = {'qkv': ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'),
          'o': ('self_attn.o_proj',), 'gate_up': ('mlp.gate_proj','mlp.up_proj'), 'down': ('mlp.down_proj',)}
LENGTHS = (1,16,17,701,2815)


def raw_weights(reader, layer, parts):
    import torch
    return tuple(torch.cat([reader.get_tensor(f'model.language_model.layers.{layer}.{part}.{suffix}')
                            for part in parts],dim=1).cuda() for suffix in ('qweight','scales','qzeros'))


def input_tensor(m,k):
    import torch
    x = torch.randn((m,k),device='cuda',dtype=torch.float16)*0.15
    # Exact zero group, range endpoints, half-integer ties and two independent scales.
    x[0,:128] = 0
    x[0,128:256] = 0.5
    x[0,128:136] = torch.tensor([7,-7,0.5,1.5,-0.5,-1.5,2.5,-2.5],device=x.device)
    return x


def audit_quantizer(x):
    import torch
    import navigation_precision_repair_kernels as old
    import navigation_w4a4_fast_20261206 as fast
    a,scales=fast.quantize(x)
    packed,refscale=old.quantize_activations(x,4)
    new_packed,new_scale,sums=fast.quantize_packed(x)
    assert torch.equal(new_packed,packed) and torch.equal(new_scale.view(torch.int32),refscale.view(torch.int32))
    shift=torch.arange(8,device=x.device)*4
    # Compare in 64-row blocks, keeping checking buffers outside the timing window.
    for start in range(0,len(x),64):
        raw=((packed[start:start+64,:,None]>>shift)&15).reshape(-1,x.shape[1])
        expected=torch.where(raw>=8,raw-16,raw).to(torch.int8)
        assert torch.equal(a[start:start+64],expected)
        assert torch.equal(expected.reshape(expected.shape[0],-1,128).sum(-1,dtype=torch.int32),sums[start:start+64])
    assert torch.equal(scales.view(torch.int32),refscale.view(torch.int32))


def compare(actual,expected):
    import torch
    mismatch=int((actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero().item())
    return dict(different_fp16_bits=mismatch,
                max_abs=float((actual-expected).abs().max().item()),elements=expected.numel())


def graph_for(fn):
    import torch
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out=fn()
    return graph,out


def shuffled_times(graphs, rng, m):
    import torch
    trials={name:[] for name in graphs}
    loops=24 if m<=17 else 4
    for _ in range(5):
        names=list(graphs)
        rng.shuffle(names)
        for name in names:
            graph=graphs[name][0]
            for _ in range(3):
                graph.replay()
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(loops):
                graph.replay()
            end.record()
            end.synchronize()
            trials[name].append(start.elapsed_time(end)/loops)
    return trials


def workload(group):
    import navigation_w4a4_fast_20261206 as fast
    receipt=read(RUN/f"baseline_{group.split('_')[0]}_v1/accepted.json")
    path=ROOT/receipt['source']
    assert digest(path)==receipt['sha256']
    raw=read(path)
    counts=Counter()
    for index in range(4,raw['timing_end_exclusive']):
        steps=read(path.parent/f'service/timing_{index:03d}.json')['steps']
        pre,*dec=steps
        assert pre['phase']=='prefill' and all(s['phase']=='decode' and s['rows']==1 for s in dec)
        counts[fast.representative(pre['rows'])]+=1
        counts[1]+=len(dec)
    return counts


def measure(directory):
    import torch
    from safetensors import safe_open
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import OutOfResources
    import navigation_precision_repair_kernels as old
    import navigation_w4a4_fast_20261206 as fast
    rng=random.Random(7)
    torch.manual_seed(7)
    torch.set_num_threads(2)
    sources={file.name:digest(file) for file in (Path(__file__),Path(old.__file__),Path(fast.__file__),
             ROOT/'checks/navigation_w4a8_opt_kernels_20261130.py')}
    native_sources={p.relative_to(ROOT).as_posix():digest(p) for p in (fast.SOURCE,fast.LIB)}
    sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(fast.LIB)],text=True)
    native_ops=sorted({line.split('*/',1)[1].split(';')[0].strip().split()[0] for line in sass.splitlines()
                       if 'IMMA.' in line and '*/' in line})
    assert any('S4' in op and 'U4' in op for op in native_ops),native_ops
    protocol=dict(registered_models=['awq_w4a4','gptq_w4a4'],selection_layer=0,confirmation_layer=18,
          representative_rows=list(LENGTHS),gpu=torch.cuda.get_device_name(),kernel_sources=sources,
          native_files=native_sources,native_sass_ops=native_ops,
          metric='CUDA event ms per replay of quantization + projection; five shuffled heated trials, source and target run on same GPU',
          eligibility='Exact FP16 bits on both layers and independent activations. 3% minimum shape gain. Pick one layout per geometry by all baseline four-case forward counts, blind to success labels.',
          variants={str(m):fast.configurations(m) for m in LENGTHS},seed=7)
    save(directory/'protocol.json',protocol)
    models={}
    for group in protocol['registered_models']:
        binding=legacy_binding(group)
        checkpoint=ROOT/binding['recipe']['model']/'model.safetensors'
        assert digest(checkpoint)==binding['model_weights_sha256']
        selected=[]
        frequencies=workload(group)
        with safe_open(str(checkpoint),framework='pt',device='cpu') as reader:
            for label,parts in LAYERS.items():
                qw,ws,z=raw_weights(reader,0,parts)
                second=raw_weights(reader,18,parts)
                k,n=qw.shape[0],ws.shape[1]
                layouts=('expanded_nk','packed_mma')
                weights={layout:fast.prepare_weight(qw,ws,z,layout) for layout in layouts}
                check_weights={layout:fast.prepare_weight(*second,layout) for layout in layouts}
                measurements=[]
                for m in LENGTHS:
                    x=input_tensor(m,k)
                    audit_quantizer(x)
                    baseline=partial(old.precision_linear,x,qw,ws,z,4,4)
                    ref=baseline()
                    configs={','.join(map(str,c)):c for c in fast.configurations(m)}
                    route={s:('packed_mma' if c[0]==-1 else 'expanded_nk') for s,c in configs.items()}
                    funcs={'baseline':baseline,**{s:partial(fast.linear,x,weights[route[s]],c) for s,c in configs.items()}}
                    errors,graphs={},{}
                    for name,fn in funcs.items():
                        try:
                            errors[name]=compare(fn(),ref)
                            if errors[name]['different_fp16_bits']==0:
                                graphs[name]=graph_for(fn)
                        except (OutOfResources,CompilationError) as exc:
                            if name=='baseline':
                                raise
                            errors[name]=dict(status='unlaunchable',reason=str(exc),different_fp16_bits=None)
                    if 'baseline' not in graphs:
                        raise ValueError('The hot reference did not reproduce its own FP16 output')
                    times=shuffled_times(graphs,rng,m)
                    med={name:statistics.median(v) for name,v in times.items()}
                    confirm_m={1:1,16:7,17:31,701:703,2815:2809}[m]
                    confirm=input_tensor(confirm_m,k)
                    confirm_ref=old.precision_linear(confirm,*second,4,4)
                    audit_quantizer(confirm)
                    winners={}
                    checks={}
                    for layout in layouts:
                        winners[layout]='baseline'
                        for key in sorted((s for s in med if route.get(s)==layout),key=med.get):
                            if med[key]>0.97*med['baseline']:
                                break
                            checks[key]=compare(fast.linear(confirm,check_weights[layout],configs[key]),confirm_ref)
                            if not checks[key]['different_fp16_bits']:
                                winners[layout]=key
                                break
                    measurements.append(dict(m=m,configs=configs,trial_ms=times,median_ms=med,confirm_rows=confirm_m,
                        numerical_checks=errors,layout_winners=winners,confirmation_checks=checks,
                        quantized_values_and_scales_exact=True))
                    del graphs,funcs,x,ref,confirm,confirm_ref
                scores={layout:sum(frequencies[r['m']]*r['median_ms'][r['layout_winners'][layout]]
                                   for r in measurements) for layout in layouts}
                layout=min(scores,key=scores.get)
                for row in measurements:
                    choice=row['layout_winners'][layout]
                    med=row['median_ms']
                    item=dict(label=label,m=row['m'],k=k,n=n,choice=choice,config=row['configs'].get(choice),
                              layout=layout,layout_scores_ms=scores,selection_ms=med[choice],original_ms=med['baseline'],
                              verification=row['confirmation_checks'].get(choice))
                    selected.append(item)
                    save(directory/f"{group}_{label}_{row['m']}.json",dict(row,**item))
                    print(group,label,row['m'],choice,round(med['baseline'],4),round(med[choice],4),flush=True)
                del weights,check_weights,qw,ws,z,second
                torch.cuda.empty_cache()
        models[group]=dict(weights_sha256=binding['model_weights_sha256'],shapes=selected,workload_counts=dict(frequencies))
    save(SELECTION,dict(protocol_sha256=digest(directory/'protocol.json'),algorithm='W4A4 dynamic per-token per-K128',
                        kernel_sources=sources,native_files=native_sources,native_sass_ops=native_ops,models=models))


def main():
    with ExitStack() as locks:
        for name in LOCKS:
            fcntl.flock(locks.enter_context((ROOT/name).open('a+')),fcntl.LOCK_EX)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        if SELECTION.exists():
            raise FileExistsError(SELECTION)
        dest=SELECTION.parent
        dest.mkdir(parents=True,exist_ok=True)
        try:
            import torch
            with torch.inference_mode():
                measure(dest)
        except BaseException:
            save(dest/f'failure_{os.getpid()}_{int(time.time())}.json',dict(traceback=traceback.format_exc()))
            raise


if __name__=='__main__':
    main()
