"""Frozen, Prefill-only cuBLASLt layouts for exact FP16 expansion of selected W4 projections."""
from collections import Counter
import ctypes as C
import os
from pathlib import Path
import subprocess
import sysconfig

from navigation_stage2_common import ROOT, digest, read


# id, tile, stages at the 2815-row anchor. Both have one K slice, no reduction, no workspace.
ROUTES = {(2560,6144): ('qkv',21,24,9), (2560,19456): ('gate_up',5,20,7)}
LOW, HIGH = 1759, 3072
SOURCE_FILES = ('w4a16_cublaslt_plan_20261205.cpp','w4a16_cublaslt_frozen_20261205.cpp',
                'navigation_w4a16_latency_kernel_20261205.py')


def library(run):
    nv = Path(sysconfig.get_paths()['purelib'])/'nvidia/cublas'
    so = run/'w4a16_cublaslt_frozen.so'
    if so.exists():
        raise FileExistsError(so)
    subprocess.run(['g++','-O2','-std=c++17','-fPIC','-shared',
                    str(ROOT/'checks/w4a16_cublaslt_frozen_20261205.cpp'),'-I'+str(nv/'include'),
                    '-I/usr/local/cuda/include','-L'+str(nv/'lib'),'-l:libcublasLt.so.12',
                    '-Wl,-rpath,'+str(nv/'lib'),'-o',str(so)],check=True)
    lib = C.CDLL(str(so))
    ptr,num = C.c_void_p,C.c_int
    lib.frozen_create.argtypes = [C.POINTER(ptr),num,num,num,num,num,num,num,C.POINTER(num),C.POINTER(num)]
    lib.frozen_run.argtypes = [ptr,num,ptr,ptr,ptr,ptr]
    lib.frozen_destroy.argtypes = [ptr]
    lib.frozen_destroy.restype = None
    return lib,so


def install():
    import navigation_w4a16_repair_kernels as repair
    original_install = repair.install_for_model

    def with_prefill_route(model):
        receipt = original_install(model)
        _loaded(model,receipt)
        return receipt

    repair.install_for_model = with_prefill_route


def _loaded(model, baseline):
    import lmdeploy.pytorch.backends.cuda.awq_modules as backend
    import torch
    import navigation_w4a16_repair_kernels as repair
    from navigation_w4a16_latency_kernel_20261205 import materialize_kn

    run = Path(os.environ['PROJECT2_STAGE2_RUN_DIR'])
    launch = read(run/'launch.json')
    assert baseline['frozen'] and baseline['loaded_module_count']==144
    assert launch['model_weights_sha256']==baseline['model_weights_sha256']
    for name in (*SOURCE_FILES,Path(__file__).name):
        assert launch['sources_sha256'][name]==digest(ROOT/'checks'/name)
    lib,so = library(run)
    plans, dense, projection_log, gate_rows = {}, {}, [], (2810,2815)
    for (k,n),(label,algo,tile,stages) in ROUTES.items():
        plan,n_ok,n_skip = C.c_void_p(),C.c_int(),C.c_int()
        ret = lib.frozen_create(C.byref(plan),LOW,HIGH,n,k,algo,tile,stages,C.byref(n_ok),C.byref(n_skip))
        if ret or n_skip.value or n_ok.value!=HIGH-LOW+1:
            raise RuntimeError(f'Frozen {label} plan rejected geometry: {ret}, supported {n_ok.value}/{HIGH-LOW+1}')
        plans[(k,n)] = plan
    rng = torch.Generator(device='cuda').manual_seed(7)
    stream = torch.cuda.current_stream().cuda_stream
    expected_bytes = 36*sum(k*n*2 for k,n in ROUTES)
    free,total = torch.cuda.mem_get_info()
    # Maximum gate buffer is a pair of [2815,19456] FP16 outputs + X and finite comparisons.
    if free < expected_bytes+300*2**20:
        raise RuntimeError(f'Missing free memory for frozen weight cache and gate: free={free} needed={expected_bytes+300*2**20}')
    resident = 0
    with torch.inference_mode():
        for name,module in model._awq_objects.items():
            q,s,z = module.qweight,module.scales,module.qzeros
            shape = (q.shape[0],s.shape[1])
            if shape not in plans:
                continue
            k,n = shape
            weight = materialize_kn(q,s,z)
            assert tuple(weight.shape)==shape and weight.is_contiguous() and weight.dtype==torch.float16
            for m in gate_rows:
                x = torch.randn((m,k),device=q.device,dtype=s.dtype,generator=rng)*.1
                expected = repair.precision_linear(x,q,s,z)
                y = s.new_empty((m,n))
                rc = lib.frozen_run(plans[shape],m,weight.data_ptr(),x.data_ptr(),y.data_ptr(),stream)
                if rc:
                    raise RuntimeError(f'{name}, M={m}, cuBLASLt status {rc}')
                if not torch.equal(y.view(torch.int16),expected.view(torch.int16)):
                    raise RuntimeError(f'{name}, M={m}, frozen Prefill output differs from native W4A16')
                del x,y,expected
            resident += weight.numel()*weight.element_size()
            dense[q.data_ptr()] = (weight,plans[shape],ROUTES[shape][0])
            projection_log.append(dict(name=name,shape=shape,bitwise_equal_rows=gate_rows))
    assert len(dense)==72 and resident==expected_bytes
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    model._fix_write('w4a16_cublaslt_install.json',dict(
        method=model._method,weights_sha256=launch['model_weights_sha256'],loaded_selected_projections=len(dense),
        original_packed_W4_retained=True,extra_resident_bytes=resident,extra_resident_mib=resident/2**20,
        cuda_free_before_mib=free/2**20,cuda_total_mib=total/2**20,
        cuda_free_after_mib=torch.cuda.mem_get_info()[0]/2**20,workspace_bytes=0,
        range_rows=[LOW,HIGH],runtime_autotune=False,algorithm_anchor_m=2815,
        plans={label:dict(id=algo,tile=tile,stages=stages,split_k=1,reduction=0)
               for label,algo,tile,stages in ROUTES.values()},compiled_library_sha256=digest(so),
        projections=projection_log))
    native = backend.wq_gemm_forward
    counts = Counter()

    def dispatch(x,qweight,qzeros,scales,w_bit=4,group_size=128,bias=None,out_features=0):
        m=x.numel()//x.shape[-1]
        if m==1:
            return native(x,qweight,qzeros,scales,w_bit,group_size,bias,out_features)
        cached = dense.get(qweight.data_ptr())
        if cached is None or not LOW<=m<=HIGH:
            counts['native']+=1
            return native(x,qweight,qzeros,scales,w_bit,group_size,bias,out_features)
        assert w_bit==4 and group_size==128 and x.dtype==torch.float16 and out_features==scales.shape[1]
        weight,plan,label = cached
        flat = x.flatten(0,-2).contiguous()
        y = flat.new_empty((m,out_features))
        rc = lib.frozen_run(plan,m,weight.data_ptr(),flat.data_ptr(),y.data_ptr(),
                            torch.cuda.current_stream(flat.device).cuda_stream)
        if rc:
            raise RuntimeError(f'cuBLASLt execution {label}: {rc}')
        counts[label]+=1
        if bias is not None:
            y = y+bias
        y = y.reshape(x.shape[:-1]+(out_features,))
        return y.unsqueeze(0) if y.ndim==2 else y

    backend.wq_gemm_forward = dispatch
    native_flush = model._fix_flush

    def flush():
        if model._fix_steps:
            n = sum(s['phase']=='prefill' for s in model._fix_steps)
            # A one-row synthetic request can be entirely native and is counted separately.
            if n and counts:
                assert sum(counts.values())==144*n
            model._fix_write(f'w4a16_cublaslt_request_{model._fix_index:04d}.json',
                             dict(index=model._fix_index,prefill_calls=dict(counts),prefill_forwards=n))
        counts.clear()
        return native_flush()

    model._fix_flush=flush
