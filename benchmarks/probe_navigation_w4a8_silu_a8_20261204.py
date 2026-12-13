"""Strict fused SiLU/A8 probe of the real gate_up-to-down Prefill MLP path.

No model deployment. Current GM Decode and all frozen sources remain intact.
CPU/default mode parses sources only; the GPU owner must pass --execute.
"""
import argparse
from datetime import datetime,timezone
import gc
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import traceback
from probe_navigation_w4a8_decode_20261204 import ROOT,FUSED,sha,write,distribution

SOURCES=('navigation_w4a8_silu_a8_fused_20261204.py','probe_navigation_w4a8_silu_a8_20261204.py',
    'probe_navigation_w4a8_decode_20261204.py','navigation_w4a8_opt_kernels_20261130.py','navigation_precision_repair_kernels.py')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--algorithm',choices=('awq','gptq'),default='awq')
    parser.add_argument('--layer',type=int,default=0);parser.add_argument('--m',type=int,choices=(17,701,2815),default=2815)
    parser.add_argument('--repeats',type=int,default=20);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    assert not(args.execute and args.check_only) and 0<=args.layer<36 and args.repeats>=5
    hashes={name:sha(ROOT/'checks'/name) for name in SOURCES}
    if not args.execute:
        import ast
        for name in SOURCES:ast.parse((ROOT/'checks'/name).read_text())
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,source_sha256=hashes)));return
    out=args.output.resolve();assert out.is_relative_to(ROOT/'logs') and not out.exists()
    import fcntl
    locks=[]
    try:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            handle=(ROOT/name).open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BaseException:handle.close();raise
            locks.append(handle)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'GPU occupied: '+compute
        out.mkdir(parents=True)
        result=dict(status='running',created_utc=datetime.now(timezone.utc).isoformat(),algorithm=args.algorithm,layer=args.layer,m=args.m,
            source_sha256=hashes,scope='Actual gate_up/down checkpoint weights; synthetic layer input; no model or HTTP claim',
            arithmetic='Native SiLU formula, explicit FP16 intermediate RN, original per-token maxabs/floor/RN A8 and frozen down GEMM',
            baseline='Native inplace SiluAndMul followed by actual noncontiguous-to-contiguous copy, A8 quant and down projection',
            graph_inner=2,cold_cache_mib=96,numerical=[],timing={})
        write(out/'result.json',result);write(out/'ownership.json',dict(controller_pid=os.getpid()))
        try:
            import torch
            from safetensors import safe_open
            import navigation_w4a8_opt_kernels_20261130 as layouts
            import navigation_w4a8_silu_a8_fused_20261204 as fused
            # This import intentionally occurs only in the GPU-owned branch;
            # lmdeploy CUDA utils performs import-time device discovery.
            import lmdeploy.pytorch.kernels.cuda.activation as activation
            from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
            native_source=Path(activation.__file__)
            native_text=native_source.read_text()
            assert 'gate = gate / (1 + fast_expf(-gate))' in native_text and 'out = gate * up' in native_text
            native_mlp=native_source.parents[2]/'models/qwen3.py'
            native_backend=native_source.parents[2]/'backends/cuda/activation.py'
            assert 'self.act_fn = SiluAndMul(inplace=True)' in native_mlp.read_text()
            assert 'out = x.chunk(2, -1)[0]' in native_backend.read_text()
            spec=json.loads((ROOT/'setup/navigation-precision-20261110.json').read_text())['groups'][args.algorithm+'_w4a8']
            model=ROOT/spec['model']/'model.safetensors'
            expected=json.loads((model.parent/'conversion_audit.json').read_text())['sha256'];assert sha(model)==expected
            selection_path=ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
            selection=json.loads(selection_path.read_text())
            assert selection['model_weights_sha256']==expected and selection['kernel_sha256']==hashes['navigation_w4a8_opt_kernels_20261130.py']
            result.update(model_weights_sha256=expected,selection_source=str(selection_path.relative_to(ROOT)),selection_sha256=sha(selection_path),
                native_activation_source=str(native_source),native_activation_sha256=sha(native_source),gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                native_mlp_source=str(native_mlp),native_mlp_sha256=sha(native_mlp),
                native_backend_source=str(native_backend),native_backend_sha256=sha(native_backend),
                cache_scope='96MiB eviction-conditioned; complete L2 invalidation not instrumented')
            prepared={};configs={}
            with safe_open(str(model),framework='pt',device='cpu') as reader,torch.inference_mode():
                for projection in ('gate_up','down'):
                    prefixes=[f'model.language_model.layers.{args.layer}.{part}' for part in FUSED[projection]]
                    qw,s,qz=[torch.cat([reader.get_tensor(prefix+'.'+suffix) for prefix in prefixes],dim=1).contiguous().cuda() for suffix in ('qweight','scales','qzeros')]
                    prepared[projection]=layouts.prepare_weight(qw,s,qz,'expanded_nk')
                    cfg=dict(next(row['config'] for row in selection['shapes'] if row['projection']==projection and row['m']==args.m))
                    assert cfg.pop('representation')=='expanded_nk' and cfg['split_k']==1;configs[projection]=cfg
                k=prepared['gate_up'].k;inner=prepared['down'].k
                assert prepared['gate_up'].n==inner*2
                torch.manual_seed(202612046+args.layer)
                x=torch.randn((args.m,k),device='cuda',dtype=torch.float16);base=x.clone()
                result.update(k=k,intermediate=inner,configs=configs)
                def native_quant(gateup):
                    activated=silu_and_mul(gateup,gateup[:,:inner])
                    assert activated.stride()==(inner*2,1) and not activated.is_contiguous()
                    return layouts.quantize_activations(activated.contiguous())
                def baseline():
                    gateup=layouts.linear(x,prepared['gate_up'],configs['gate_up'])
                    a,scales=native_quant(gateup)
                    return layouts.linear_from_quantized(a,scales,prepared['down'],configs['down'])
                def candidate():
                    gateup=layouts.linear(x,prepared['gate_up'],configs['gate_up'])
                    a,scales=fused.quantize(gateup)
                    return layouts.linear_from_quantized(a,scales,prepared['down'],configs['down'])
                def exact(a,b):
                    return bool(torch.isfinite(a).all() and torch.isfinite(b).all()) and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
                for pattern in ('actual_weight_random','zero','tiny','input_outlier_10'):
                    x.copy_(base)
                    if pattern=='zero':x.zero_()
                    elif pattern=='tiny':x.mul_(1.e-7)
                    elif pattern=='input_outlier_10':x[0,0]=10.;x[0,-1]=-10.
                    gateup=layouts.linear(x,prepared['gate_up'],configs['gate_up'])
                    native_buffer=gateup.clone()
                    half=silu_and_mul(native_buffer,native_buffer[:,:inner]).contiguous()
                    a,scales=layouts.quantize_activations(half)
                    fq,fs,fh=fused.quantize(gateup,emit_half=True)
                    result['numerical'].append(dict(pattern=pattern,half_bitwise_finite=exact(half,fh),
                        a8_bitwise=exact(a,fq),scale_bitwise_finite=exact(scales,fs),full_mlp_bitwise_finite=exact(baseline(),candidate())))
                    write(out/'result.json',result)
                x.copy_(base)
                def capture(fn,inner):
                    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):fn()
                    torch.cuda.current_stream().wait_stream(stream)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(inner):output=fn()
                    graph.replay();torch.cuda.synchronize();return graph,output
                funcs={'native_inplace_silu_copy_quant_down':baseline,'fused_fp16_silu_a8_down':candidate}
                graphs={};dynamic=[]
                for name,fn in funcs.items():
                    unit,uy=capture(fn,1);warm,wy=capture(fn,2);graphs[name]=(unit,warm,uy,wy)
                for pattern in ('base','independent_random','zero'):
                    if pattern=='base':x.copy_(base)
                    elif pattern=='zero':x.zero_()
                    else:
                        torch.manual_seed(171204+args.layer);x.copy_(torch.randn_like(x))
                    reference=baseline()
                    for name,(unit,warm,uy,wy) in graphs.items():
                        unit.replay();warm.replay();torch.cuda.synchronize()
                        dynamic.append(dict(pattern=pattern,arm=name,unit_bitwise_finite=exact(uy,reference),repeated_bitwise_finite=exact(wy,reference)))
                result['dynamic_graph_numeric']=dynamic
                x.copy_(base)
                for unit,warm,_,_ in graphs.values():unit.replay();warm.replay()
                torch.cuda.synchronize()
                eviction=torch.empty(96*1024*1024,dtype=torch.uint8,device='cuda')
                values={name:{mode:[] for mode in ('warm_graph','cold_graph')} for name in graphs};orders=[]
                rng=random.Random(61204+args.layer+args.m)
                for mode in ('warm_graph','cold_graph'):
                    for repeat in range(args.repeats):
                        order=list(graphs);rng.shuffle(order);orders.append(dict(mode=mode,repeat=repeat,order=order))
                        for name in order:
                            if mode=='cold_graph':eviction.fill_(repeat%251)
                            else:graphs[name][1].replay()
                            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            begin.record();graphs[name][0 if mode=='cold_graph' else 1].replay();end.record();end.synchronize()
                            values[name][mode].append(begin.elapsed_time(end)/(1 if mode=='cold_graph' else 2))
                result['timing']={name:{mode:distribution(v) for mode,v in bymode.items()} for name,bymode in values.items()}
                result['randomized_arm_order']=orders
                result['strict_gate_passed']=all(all(row[key] for key in ('half_bitwise_finite','a8_bitwise','scale_bitwise_finite','full_mlp_bitwise_finite')) for row in result['numerical']) and all(row['unit_bitwise_finite'] and row['repeated_bitwise_finite'] for row in dynamic)
            assert all(sha(ROOT/'checks'/name)==value for name,value in hashes.items())
            assert sha(selection_path)==result['selection_sha256'] and sha(native_source)==result['native_activation_sha256']
            assert sha(native_mlp)==result['native_mlp_sha256'] and sha(native_backend)==result['native_backend_sha256']
            result.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat());write(out/'result.json',result)
            print(json.dumps(dict(status='complete',strict_gate_passed=result['strict_gate_passed'],p50={name:{mode:v['p50_ms'] for mode,v in bymode.items()} for name,bymode in result['timing'].items()})),flush=True)
        except BaseException as error:
            result.update(status='failed',error=repr(error),traceback=traceback.format_exc());write(out/'result.json',result);raise
    finally:
        for handle in reversed(locks):fcntl.flock(handle,fcntl.LOCK_UN);handle.close()


if __name__=='__main__':main()
