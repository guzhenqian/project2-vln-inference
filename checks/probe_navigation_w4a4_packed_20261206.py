"""Screen M1 kernels that share the packed INT4 Prefill cache; reuse the frozen Prefill measurements."""
from contextlib import ExitStack
from functools import partial
import fcntl
from pathlib import Path
import random
import statistics
import subprocess
import traceback

from navigation_stage2_common import ROOT,digest,read
from probe_navigation_w4a4_pilot_20261206 import LAYERS,compare,graph_for,input_tensor,raw_weights,shuffled_times
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS,save
from serve_navigation_w4a4_pilot_20261206 import RUN,SELECTION,legacy_binding


PACKED=RUN/'packed_followup_v1/selection.json'


def measure():
    import torch
    from safetensors import safe_open
    import navigation_w4a4_fast_20261206 as fast
    import navigation_w4a4_packed_decode_20261206 as packed
    import navigation_precision_repair_kernels as old
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import OutOfResources
    torch.manual_seed(99)
    torch.set_num_threads(2)
    rng=random.Random(99)
    base=read(SELECTION)
    assert all(digest(ROOT/'checks'/name)==v for name,v in base['kernel_sources'].items())
    sources=dict(base['kernel_sources'])
    for p in (Path(__file__),Path(packed.__file__),ROOT/'checks/navigation_w4a8_decode_dp4a_20261204.py'):
        sources[p.name]=digest(p)
    models={}
    protocols={}
    for group,primary in base['models'].items():
        binding=legacy_binding(group)
        checkpoint=ROOT/binding['recipe']['model']/'model.safetensors'
        assert digest(checkpoint)==primary['weights_sha256']
        shapes=[]
        cum_before=cum_after=0.
        with safe_open(str(checkpoint),framework='pt',device='cpu') as reader:
            for label,parts in LAYERS.items():
                original=sorted((s for s in primary['shapes'] if s['label']==label),key=lambda s:s['m'])
                assert [s['m'] for s in original]==[1,16,17,701,2815]
                m1=original[0]
                qw,ws,z=raw_weights(reader,0,parts)
                k,n=qw.shape[0],ws.shape[1]
                x=input_tensor(1,k)
                w=fast.prepare_weight(qw,ws,z,'packed_mma')
                byte=fast.prepare_weight(qw,ws,z,'expanded_nk')
                ref=partial(old.precision_linear,x,qw,ws,z,4,4)
                configs={','.join(map(str,c)):c for c in packed.configurations()}
                funcs={'baseline':ref,'current':partial(fast.linear,x,byte,m1['config']) if m1['config'] else ref}
                funcs.update({key:partial(packed.linear,x,w,c) for key,c in configs.items()})
                expected=ref()
                gates,graphs={},{}
                for key,fn in funcs.items():
                    try:
                        gates[key]=compare(fn(),expected)
                        if gates[key]['different_fp16_bits']==0:
                            graphs[key]=graph_for(fn)
                    except (OutOfResources,CompilationError) as exc:
                        if key in ('current','baseline'):
                            raise
                        gates[key]=dict(status='unlaunchable',reason=str(exc),different_fp16_bits=None)
                assert {'baseline','current'}<=graphs.keys()
                times=shuffled_times(graphs,rng,1)
                med={name:statistics.median(v) for name,v in times.items()}
                second=raw_weights(reader,18,parts)
                confirmation_weight=fast.prepare_weight(*second,'packed_mma')
                h=input_tensor(1,k)
                expected2=old.precision_linear(h,*second,4,4)
                key='baseline'
                for name in sorted((s for s in med if s in configs),key=med.get):
                    if med[name]>=.97*med['baseline']:
                        break
                    gate=compare(packed.linear(h,confirmation_weight,configs[name]),expected2)
                    gates[name]['confirmation']=gate
                    if gate['different_fp16_bits']==0:
                        key=name
                        break
                # Express both M1 options on the same earlier timing scale.
                # Higher-row benchmarks are reused byte-for-byte from the frozen first screen.
                norm=m1['selection_ms']/med['current']
                options=[]
                for s in original:
                    fixed=read(SELECTION.parent/f"{group}_{label}_{s['m']}.json")
                    if s['m']==1:
                        c=configs.get(key)
                        candidate=dict(choice=key,config=c,ms=norm*med[key])
                    else:
                        choice=fixed['layout_winners']['packed_mma']
                        candidate=dict(choice=choice,config=fixed['configs'].get(choice),ms=fixed['median_ms'][choice])
                    options.append(candidate)
                freq=primary['workload_counts']
                before=sum(s['selection_ms']*freq.get(str(s['m']),0) for s in original)
                after=sum(c['ms']*freq.get(str(s['m']),0) for s,c in zip(original,options,strict=True))
                choose=after<before*.99
                cum_before+=before
                cum_after+=after if choose else before
                for s,c in zip(original,options,strict=True):
                    item=dict(s)
                    if choose:
                        item.update(choice=c['choice'],config=c['config'],layout='packed_mma',selection_ms=c['ms'])
                    shapes.append(item)
                record=dict(label=label,k=k,n=n,numerical_checks=gates,trial_ms=times,median_ms=med,
                    m1_packed_choice=key,m1_normalization_factor=norm,weighted_current_ms=before,weighted_packed_ms=after,
                    choose_packed=choose,projection_cache_mib=dict(packed=w.additional_resident_bytes/2**20,expanded=byte.additional_resident_bytes/2**20))
                save(PACKED.parent/f'{group}_{label}.json',record)
                print(group,label,round(med['current'],4),round(med[key],4),'packed' if choose else 'existing',flush=True)
                del funcs,graphs,qw,ws,z,byte,w,second,confirmation_weight
                torch.cuda.empty_cache()
        models[group]=dict(weights_sha256=primary['weights_sha256'],shapes=shapes,workload_counts=primary['workload_counts'])
        protocols[group]=dict(weighted_current_ms=cum_before,weighted_selected_ms=cum_after,
            estimated_projection_reduction_pct=(1-cum_after/cum_before)*100,
            selected_packed_shapes=sorted({s['label'] for s in shapes if s['layout']=='packed_mma'}))
    save(PACKED,dict(kernel_sources=sources,native_files=base['native_files'],native_sass_ops=base['native_sass_ops'],
        original_selection_sha256=digest(SELECTION),models=models,comparison=protocols,
        policy='Same four-case baseline forward counts. One physical cache per projection. Switch layout only when weighted projection cost falls at least 1%.'))


if __name__=='__main__':
    with ExitStack() as locks:
        for name in LOCKS:
            fcntl.flock(locks.enter_context((ROOT/name).open('a+')),fcntl.LOCK_EX)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not PACKED.exists()
        PACKED.parent.mkdir(exist_ok=True,parents=True)
        try:
            import torch
            with torch.inference_mode():
                measure()
        except BaseException:
            save(PACKED.parent/'failure.json',dict(traceback=traceback.format_exc()))
            raise
