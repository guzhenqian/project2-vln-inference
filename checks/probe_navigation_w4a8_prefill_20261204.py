"""Independent exact-rule Prefill probe: accepted NK vs group-major cache vs predeclared wide tile.

Actual weights, synthetic FP16 activations, operator-only. Existing model and
GM Decode are never changed. CUDA is initialized only under --execute.
"""
import argparse
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import traceback
from probe_navigation_w4a8_decode_20261204 import ROOT,FUSED,sha,write,distribution

SOURCES=('navigation_w4a8_prefill_groupmajor_20261204.py','probe_navigation_w4a8_prefill_20261204.py',
    'probe_navigation_w4a8_decode_20261204.py','navigation_precision_repair_kernels.py','navigation_w4a8_opt_kernels_20261130.py')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--algorithm',choices=('awq','gptq'),default='awq')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--m',type=int,choices=(17,701,2815),default=2815)
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--projections',nargs='+',choices=list(FUSED),default=list(FUSED))
    args=parser.parse_args()
    assert not (args.execute and args.check_only) and 0<=args.layer<36 and args.repeats>=5
    hashes={name:sha(ROOT/'checks'/name) for name in SOURCES}
    if not args.execute:
        import ast
        for name in SOURCES:ast.parse((ROOT/'checks'/name).read_text(encoding='utf-8'))
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,source_sha256=hashes)))
        return
    assert args.output is not None
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    import fcntl
    locks=[]
    try:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            handle=(ROOT/name).open('a+')
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(handle)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'GPU occupied: '+compute
        out.mkdir(parents=True)
        result=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),algorithm=args.algorithm,
            source_sha256=hashes,scope='Real checkpoint; synthetic activations; operator-only Prefill test; not deployed.',
            split_k=1,graph_inner=2,cold_cache_mib=96,m=args.m,
            memory_note='Both exact INT8 NK and group-major copies are separate per-projection microbenchmark allocations, sharing scales/zeros. Potential deployment would replace the existing INT8 cache, not add another resident fullmodel cache. GM Decode is untouched.',
            projection_results=[])
        write(out/'result.json',result)
        write(out/'ownership.json',dict(controller_pid=os.getpid()))
        try:
            import torch
            from safetensors import safe_open
            import navigation_w4a8_opt_kernels_20261130 as layouts
            import navigation_w4a8_prefill_groupmajor_20261204 as groupmajor
            spec=json.loads((ROOT/'setup/navigation-precision-20261110.json').read_text(encoding='utf-8'))['groups'][args.algorithm+'_w4a8']
            model=ROOT/spec['model']/'model.safetensors'
            expected=json.loads((model.parent/'conversion_audit.json').read_text(encoding='utf-8'))['sha256']
            assert sha(model)==expected
            selection_path=ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
            selection=json.loads(selection_path.read_text())
            assert selection['model_weights_sha256']==expected
            assert selection['kernel_sha256']==sha(ROOT/'checks/navigation_w4a8_opt_kernels_20261130.py')
            result.update(selection_source=str(selection_path.relative_to(ROOT)),selection_sha256=sha(selection_path))
            properties=torch.cuda.get_device_properties(0)
            result.update(model_weights_sha256=expected,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                l2_cache_size_bytes=getattr(properties,'L2_cache_size',getattr(properties,'l2_cache_size',None)),
                cache_scope='96MiB eviction-conditioned; complete cache invalidation is not directly instrumented.')
            eviction=torch.empty(96*1024*1024,dtype=torch.uint8,device='cuda')
            def numerical(y,ref):
                finite=bool(torch.isfinite(y).all()) and bool(torch.isfinite(ref).all())
                bitwise=torch.equal(y.contiguous().view(torch.uint8),ref.contiguous().view(torch.uint8))
                if not finite:
                    return dict(exact=False,bitwise_equal=bitwise,finite=False,mismatch_count=None,relative_l2=None,max_abs=None)
                delta=y.float()-ref.float()
                return dict(exact=torch.equal(y,ref),bitwise_equal=bitwise,finite=finite,
                    mismatch_count=int((y!=ref).sum()),relative_l2=float(delta.norm()/ref.float().norm().clamp_min(1.e-30)),max_abs=float(delta.abs().max()))
            def capture(fn,inner):
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):fn()
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(inner):output=fn()
                graph.replay();torch.cuda.synchronize()
                return graph,output
            with safe_open(str(model),framework='pt',device='cpu') as reader,torch.inference_mode():
                for projection in args.projections:
                    prefixes=[f'model.language_model.layers.{args.layer}.{part}' for part in FUSED[projection]]
                    qw,s,qz=[torch.cat([reader.get_tensor(prefix+'.'+suffix) for prefix in prefixes],dim=1).contiguous().cuda() for suffix in ('qweight','scales','qzeros')]
                    k,n=qw.shape[0],s.shape[1]
                    expanded=layouts.prepare_weight(qw,s,qz,'expanded_nk')
                    grouped=groupmajor.prepare_groupmajor(expanded)
                    layout_exact=torch.equal(grouped.weight.permute(1,0,2),expanded.weight.view(n,k//128,128))
                    assert layout_exact
                    cfg=dict(next(row['config'] for row in selection['shapes'] if (row['m'],row['k'],row['n'])==(args.m,k,n)))
                    assert cfg.pop('representation')=='expanded_nk' and cfg['split_k']==1
                    wide=dict(bm=128,bn=128,split_k=1,num_warps=8,num_stages=3,group_m=8)
                    torch.manual_seed(202612045+args.layer)
                    x=torch.randn((args.m,k),dtype=torch.float16,device='cuda');base=x.clone()
                    funcs={'accepted_expanded_nk':lambda:layouts.linear(x,expanded,cfg),
                        'expanded_groupmajor_same_tile':lambda:groupmajor.linear(x,grouped,cfg),
                        'expanded_nk_wide_s3':lambda:layouts.linear(x,expanded,wide)}
                    row=dict(layer=args.layer,projection=projection,m=args.m,k=k,n=n,
                        expanded_extra_bytes=expanded.additional_resident_bytes,groupmajor_extra_bytes=grouped.additional_resident_bytes,
                        baseline_config=cfg,predeclared_wide_config=wide,
                        groupmajor_weight_shape=list(grouped.weight.shape),groupmajor_weight_stride=list(grouped.weight.stride()),
                        layout_roundtrip_bitwise_equal=layout_exact,arithmetic_change=False,
                        candidates={},randomized_arm_order=[])
                    for name,fn in funcs.items():
                        try:
                            gates=[]
                            for pattern in ('random','zero','tiny','outlier'):
                                if pattern=='random':x.copy_(base)
                                elif pattern=='zero':x.zero_()
                                elif pattern=='tiny':x.copy_(base*1.e-7)
                                else:x.copy_(base);x[0,0]=1000;x[0,-1]=-1000
                                gates.append(dict(pattern=pattern,**numerical(fn(),funcs['accepted_expanded_nk']())))
                            row['candidates'][name]=dict(status='numeric_checked',numeric=gates,all_bitwise_equal=all(g['bitwise_equal'] and g['finite'] for g in gates))
                        except Exception as exc:
                            if 'CUDA error' in str(exc):raise
                            row['candidates'][name]=dict(status='failed',error=repr(exc))
                    x.copy_(base);graphs={}
                    for name,fn in funcs.items():
                        if row['candidates'][name]['status']!='numeric_checked':continue
                        unit,unit_y=capture(fn,1);warm,warm_y=capture(fn,2)
                        row['candidates'][name]['graph_numeric']=numerical(unit_y,funcs['accepted_expanded_nk']())
                        dynamic=[]
                        for changed_pattern in ('independent_random','zero'):
                            if changed_pattern=='zero':x.zero_()
                            else:
                                torch.manual_seed(91204+args.layer+k)
                                x.copy_(torch.randn_like(x))
                            unit.replay();warm.replay();torch.cuda.synchronize()
                            reference=funcs['accepted_expanded_nk']()
                            dynamic.append(dict(pattern=changed_pattern,unit=numerical(unit_y,reference),repeated=numerical(warm_y,reference)))
                        x.copy_(base);unit.replay();warm.replay();torch.cuda.synchronize()
                        row['candidates'][name]['dynamic_graph_numeric']=dynamic
                        graphs[name]=(unit,warm,unit_y,warm_y)
                    values={name:{mode:[] for mode in ('warm_graph','cold_graph')} for name in graphs}
                    rng=random.Random(484+k+args.layer+args.m)
                    for mode in ('warm_graph','cold_graph'):
                        for repeat in range(args.repeats):
                            order=list(graphs);rng.shuffle(order)
                            row['randomized_arm_order'].append(dict(mode=mode,repeat=repeat,order=order))
                            for name in order:
                                if mode=='cold_graph':eviction.fill_(repeat%251)
                                else:graphs[name][1].replay()
                                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                                begin.record();graphs[name][0 if mode=='cold_graph' else 1].replay();end.record();end.synchronize()
                                values[name][mode].append(begin.elapsed_time(end)/(1 if mode=='cold_graph' else 2))
                    for name,by_mode in values.items():
                        item=row['candidates'][name]
                        item['timing']={mode:distribution(samples) for mode,samples in by_mode.items()}
                        graph_gates=[item['graph_numeric']]+[item['dynamic_graph_numeric'][i][mode] for i in range(2) for mode in ('unit','repeated')]
                        item['status']='measured_exact' if item['all_bitwise_equal'] and all(g['bitwise_equal'] and g['finite'] for g in graph_gates) else 'measured_not_exact'
                    result['projection_results'].append(row);write(out/'result.json',result)
                    print(json.dumps(dict(projection=projection,candidates={name:dict(status=item['status'],p50={mode:d['p50_ms'] for mode,d in item.get('timing',{}).items()}) for name,item in row['candidates'].items()})),flush=True)
                    del qw,s,qz,expanded,grouped,x,base,funcs,graphs
                    gc.collect();torch.cuda.empty_cache()
            assert all(sha(ROOT/'checks'/name)==expected_sha for name,expected_sha in hashes.items())
            assert sha(selection_path)==result['selection_sha256']
            result.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat());write(out/'result.json',result)
        except BaseException as error:
            result.update(status='failed',error=repr(error),traceback=traceback.format_exc());write(out/'result.json',result)
            raise
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle,fcntl.LOCK_UN);handle.close()


if __name__=='__main__':main()
