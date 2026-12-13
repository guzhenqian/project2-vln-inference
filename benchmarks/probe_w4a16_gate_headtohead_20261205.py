"""Compare original, exact frozen cuBLASLt and fused gate kernels on identical MLP inputs."""
from contextlib import ExitStack
import ctypes as C
import fcntl
import random
import statistics
import subprocess

from navigation_stage2_common import ROOT, GROUPS, read, write, digest


def main():
    import torch
    from safetensors import safe_open
    import navigation_w4a16_repair_kernels as repair
    import navigation_w4a16_fused_gate_20261205 as fusion
    import navigation_w4a16_cublaslt_runtime_20261205 as lt
    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul
    from navigation_w4a16_latency_kernel_20261205 import materialize_kn
    from probe_w4a16_latency_kernel_20261205 import HISTORY,NATIVE
    work=ROOT/'logs/navigation_w4a16_latency_20261205/gate_headtohead_v1'
    rows=[]
    with ExitStack() as stack,torch.inference_mode():
        for p in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            h=stack.enter_context((ROOT/p).open('a+'))
            fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        work.mkdir()
        lib,_=lt.library(work)
        plan=C.c_void_p()
        ok,bad=C.c_int(),C.c_int()
        _,alg,tile,stages=lt.ROUTES[2560,19456]
        assert lib.frozen_create(C.byref(plan),2810,2844,19456,2560,alg,tile,stages,C.byref(ok),C.byref(bad))==0
        assert ok.value==35 and bad.value==0
        torch.manual_seed(7)
        rng=random.Random(7)
        for method in ('awq','gptq'):
            table=read(NATIVE/HISTORY[method]/'service/repair_execution_audit.json')['frozen_launch_table']
            configs={(e['k'],e['n']):repair._config_from_kwargs(e['configs']['2815']) for e in table['shapes']}
            path=ROOT/GROUPS[method]['model']/'model.safetensors'
            assert digest(path)==table['model_weights_sha256']
            with safe_open(str(path),framework='pt',device='cpu') as rd:
                for layer,m in ((0,2815),(18,2825),(23,2844)):
                    def get(parts,field):
                        return torch.cat([rd.get_tensor(f'model.language_model.layers.{layer}.mlp.{part}_proj.{field}')
                                          for part in parts],dim=1).contiguous().cuda()
                    qw,s,z=[get(('gate','up'),t) for t in ('qweight','scales','qzeros')]
                    dw,ds,dz=[get(('down',),t) for t in ('qweight','scales','qzeros')]
                    dense=materialize_kn(qw,s,z)
                    inter=fusion.interleave(dense,64)
                    x=torch.randn((m,2560),device='cuda',dtype=torch.float16)*.1
                    def native(compact=False):
                        gu=repair._launch(x,qw,s,z,repair._generic_jit,configs[2560,19456])
                        return silu_and_mul(gu,out=None if compact else gu[:,:9728])
                    def cublas(compact=False):
                        gu=x.new_empty((m,19456))
                        assert not lib.frozen_run(plan,m,dense.data_ptr(),x.data_ptr(),gu.data_ptr(),torch.cuda.current_stream().cuda_stream)
                        return silu_and_mul(gu,out=None if compact else gu[:,:9728])
                    ops=dict(native=native,cublaslt=cublas,native_compact=lambda:native(True),
                        cublaslt_compact=lambda:cublas(True),
                        fused_dense=lambda:fusion.run(x,dense,s,z,(64,64,4,2),interleaved=False,packed=False),
                        fused_interleaved=lambda:fusion.run(x,inter,s,z,(64,128,4,2),interleaved=True,packed=False))
                    for tail in (False,True):
                        tested=dict(ops)
                        if tail:
                            tested.update(native_strided_down=native,cublaslt_strided_down=cublas)
                        def evaluate(key):
                            fn=tested[key]
                            a=fn()
                            if tail:
                                # The repaired service makes the activation contiguous
                                # before down_proj. Native in-place SiLU returns a slice.
                                v=a if key.endswith('strided_down') else a.contiguous()
                                return repair._launch(v,dw,ds,dz,repair._generic_jit,configs[9728,2560])
                            return a
                        expected=evaluate('native')
                        exact={k:torch.equal(expected.contiguous().view(torch.int16),evaluate(k).contiguous().view(torch.int16))
                               for k in tested}
                        keys=list(tested)
                        samples={k:[] for k in keys}
                        for _ in range(15):
                            rng.shuffle(keys)
                            for key in keys:
                                a,b=(torch.cuda.Event(enable_timing=True) for i in range(2))
                                a.record()
                                for _ in range(3):
                                    evaluate(key)
                                b.record()
                                b.synchronize()
                                samples[key].append(a.elapsed_time(b)/3)
                        median={k:statistics.median(v) for k,v in samples.items()}
                        rows.append(dict(method=method,layer=layer,m=m,inclusive_down=tail,
                                         exact=exact,median_ms=median,samples_ms=samples))
                        print(method,layer,m,tail,exact,median,flush=True)
        lib.frozen_destroy(plan)
        write(work/'result.json',dict(status='complete',rows=rows))


if __name__=='__main__':
    main()
