"""Exclusive GPU microprobe; real W4 checkpoints, synthetic M1 activations.

No model service or production hook is changed. Default is CPU --check-only.
--execute requires an idle GPU and the two shared project experiment locks.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import traceback

ROOT = Path(__file__).resolve().parents[1]
FUSED = {'qkv':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],
    'o':['self_attn.o_proj'],'gate_up':['mlp.gate_proj','mlp.up_proj'],'down':['mlp.down_proj']}
SOURCES = ('navigation_w4a8_decode_gemv_20261204.py','navigation_precision_repair_kernels.py',
    'navigation_w4a8_opt_kernels_20261130.py','probe_navigation_w4a8_decode_20261204.py')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def distribution(values):
    values = sorted(values)
    p = .95*(len(values)-1)
    return dict(p50_ms=statistics.median(values),p95_ms=values[math.floor(p)]+(values[math.ceil(p)]-values[math.floor(p)])*(p-math.floor(p)),samples_ms=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--check-only',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--algorithm',choices=('awq','gptq'),default='awq')
    parser.add_argument('--layers',nargs='+',type=int,default=[0])
    parser.add_argument('--projections',nargs='+',choices=list(FUSED),default=list(FUSED))
    parser.add_argument('--repeats',type=int,default=30)
    parser.add_argument('--graph-inner',type=int,default=16)
    parser.add_argument('--cold-cache-mib',type=int,default=96)
    args = parser.parse_args()
    assert all(layer in range(36) for layer in args.layers) and args.repeats >= 5 and args.graph_inner >= 1
    hashes = {name:sha(ROOT/'checks'/name) for name in SOURCES}
    if not args.execute:
        import ast
        for name in SOURCES:
            ast.parse((ROOT/'checks'/name).read_text(encoding='utf-8'))
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,source_sha256=hashes,
            candidates=['old_packed_mma','packed_gemv_bn16','packed_gemv_bn32','packed_gemv_bn64',
                'expanded_gemv_bn16','expanded_gemv_bn32','expanded_mma_m1'],
            note='Real checkpoint with synthetic activations; no fullmodel or HTTP gain established.'),ensure_ascii=False))
        return
    assert args.output is not None
    out = args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    import fcntl
    locks = []
    try:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            handle = (ROOT/name).open('a+')
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(handle)
        compute = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute, 'GPU already occupied: '+compute
        out.mkdir(parents=True)
        result = dict(status='running',algorithm=args.algorithm,created_utc=datetime.now(timezone.utc).isoformat(),
            source_sha256=hashes,scope='Operator-only experimental probe. Real frozen weights; synthetic M1 activation patterns. No navigation or HTTP equivalence/speed claim.',
            split_k=4,group_sum_order='same contiguous groups per split as original balanced M1; original final reduce',
            graph_inner=args.graph_inner,cold_cache_mib=args.cold_cache_mib,
            cold_scope='Evict with separate GPU buffer before timed single-projection graph; eviction excluded from event interval. Not a measured fullmodel cache trace.',
            projection_results=[])
        write(out/'result.json',result)
        write(out/'ownership.json',dict(controller_pid=os.getpid(),locks=[name for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock')]))
        try:
            import torch
            from safetensors import safe_open
            import navigation_precision_repair_kernels as old
            import navigation_w4a8_opt_kernels_20261130 as prefill
            import navigation_w4a8_decode_gemv_20261204 as candidate
            torch.backends.cuda.matmul.allow_tf32 = False
            spec = json.loads((ROOT/'setup/navigation-precision-20261110.json').read_text(encoding='utf-8'))['groups'][args.algorithm+'_w4a8']
            model = ROOT/spec['model']/'model.safetensors'
            expected = json.loads((model.parent/'conversion_audit.json').read_text(encoding='utf-8'))['sha256']
            assert sha(model) == expected
            result.update(model_weights_sha256=expected,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__)
            eviction = torch.empty(args.cold_cache_mib*1024*1024,dtype=torch.uint8,device='cuda')

            def numerical(y,ref):
                delta = y.float()-ref.float()
                finite = bool(torch.isfinite(y).all())
                return dict(exact=torch.equal(y,ref),finite=finite,mismatch_count=int((y != ref).sum()),
                    max_abs=float(delta.abs().max()),relative_l2=float(delta.norm()/ref.float().norm().clamp_min(1.e-30)))

            def capture(fn,inner):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(inner):
                        output = fn()
                graph.replay()
                torch.cuda.synchronize()
                return graph,output

            with safe_open(str(model),framework='pt',device='cpu') as reader,torch.inference_mode():
                for layer in args.layers:
                    for projection in args.projections:
                        prefixes = [f'model.language_model.layers.{layer}.{part}' for part in FUSED[projection]]
                        qw,s,qz = [torch.cat([reader.get_tensor(prefix+'.'+suffix) for prefix in prefixes],dim=1).contiguous().cuda()
                            for suffix in ('qweight','scales','qzeros')]
                        k,n = qw.shape[0],s.shape[1]
                        prepared = prefill.prepare_weight(qw,s,qz,'expanded_nk')
                        torch.manual_seed(20261204+layer)
                        x = torch.randn((1,k),device='cuda',dtype=torch.float16)
                        base_x = x.clone()
                        cfg = dict(bm=16,bn=64,split_k=4,num_warps=4,num_stages=2,group_m=8)
                        funcs = {'old_packed_mma':lambda:old.precision_linear(x,qw,s,qz,4,8),
                            'expanded_mma_m1':lambda:prefill.linear(x,prepared,cfg)}
                        for bn in (16,32,64):
                            funcs['packed_gemv_bn'+str(bn)] = lambda bn=bn:candidate.linear(x,qw,s,qz,bn=bn)
                        for bn in (16,32):
                            funcs['expanded_gemv_bn'+str(bn)] = lambda bn=bn:candidate.linear(x,qw,s,qz,prepared.weight,bn=bn)
                        row = dict(layer=layer,projection=projection,k=k,n=n,m=1,
                            original_weight_bytes=qw.numel()*qw.element_size(),additional_expanded_bytes=prepared.additional_resident_bytes,
                            candidates={},randomized_arm_order=[],numerical_patterns=['random','zero','tiny','outlier'])
                        baseline = funcs['old_packed_mma']()
                        for name,fn in funcs.items():
                            try:
                                gates = []
                                for pattern in row['numerical_patterns']:
                                    if pattern == 'random': x.copy_(base_x)
                                    elif pattern == 'zero': x.zero_()
                                    elif pattern == 'tiny': x.copy_(base_x*1.e-7)
                                    else:
                                        x.copy_(base_x)
                                        x[0,0] = 1000
                                        x[0,-1] = -1000
                                    gates.append(dict(pattern=pattern,**numerical(fn(),funcs['old_packed_mma']())))
                                row['candidates'][name] = dict(status='numerically_checked',numeric=gates,
                                    all_bitwise_equal=all(gate['exact'] for gate in gates))
                            except Exception as exc:
                                if 'CUDA error' in str(exc): raise
                                row['candidates'][name] = dict(status='candidate_failed',error=repr(exc))
                        x.copy_(base_x)
                        graphs = {}
                        for name,fn in funcs.items():
                            if row['candidates'][name]['status'] != 'numerically_checked': continue
                            unit,unit_output = capture(fn,1)
                            repeated,repeated_output = capture(fn,args.graph_inner)
                            check = numerical(unit_output,funcs['old_packed_mma']())
                            row['candidates'][name]['captured_output'] = check
                            graphs[name] = (unit,repeated,unit_output,repeated_output)
                        measured = {name:{mode:[] for mode in ('warm_graph','cold_graph')} for name in graphs}
                        rng = random.Random(77+layer+k)
                        for mode in ('warm_graph','cold_graph'):
                            for repeat in range(args.repeats):
                                names = list(graphs)
                                rng.shuffle(names)
                                row['randomized_arm_order'].append(dict(mode=mode,repeat=repeat,order=names))
                                for name in names:
                                    graph = graphs[name][0 if mode == 'cold_graph' else 1]
                                    if mode == 'cold_graph': eviction.fill_(repeat%251)
                                    begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                                    begin.record(); graph.replay(); end.record(); end.synchronize()
                                    measured[name][mode].append(begin.elapsed_time(end)/(1 if mode == 'cold_graph' else args.graph_inner))
                        for name,modes in measured.items():
                            row['candidates'][name]['timing'] = {mode:distribution(values) for mode,values in modes.items()}
                            row['candidates'][name]['status'] = 'measured_exact' if row['candidates'][name]['all_bitwise_equal'] and row['candidates'][name]['captured_output']['exact'] else 'measured_not_exact'
                        result['projection_results'].append(row)
                        write(out/'result.json',result)
                        print(json.dumps(dict(projection=projection,layer=layer,
                            candidates={name:dict(status=value['status'],p50_ms={mode:timing['p50_ms'] for mode,timing in value.get('timing',{}).items()}) for name,value in row['candidates'].items()})),flush=True)
                        del graphs,funcs,baseline,prepared,x,base_x,qw,s,qz
                        gc.collect()
                        torch.cuda.empty_cache()
            assert all(sha(ROOT/'checks'/name) == value for name,value in hashes.items())
            result.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat())
            write(out/'result.json',result)
        except BaseException as exc:
            result.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
            write(out/'result.json',result)
            raise
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle,fcntl.LOCK_UN)
            handle.close()


if __name__ == '__main__':
    main()
