"""Isolated W4A16 Prefill launches for the repaired LMDeploy representation."""
import torch
import triton
import triton.language as tl
from lmdeploy.pytorch.kernels.cuda.awq_kernels import awq_linear_kernel
from navigation_w4a16_repair_kernels import _launch


SOURCE_FILES = ('navigation_w4a16_decode_blocked_20261205.py',)
SELECTION_FILES = ('logs/navigation_w4a16_latency_20261205/kernel_v1_selection.json',)
_packed = triton.jit(awq_linear_kernel.fn.fn, do_not_specialize=['M'])


def tuned_packed(x, qweight, scales, qzeros, bm, bn, warps, stages):
    config = triton.Config(dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, GROUP_SIZE_M=8,
                                NUM_STAGES=stages), num_warps=warps, num_stages=3)
    return _launch(x, qweight, scales, qzeros, _packed, config)


@triton.jit(do_not_specialize=['M'])
def _dense_dot(A, W, C, M, K: tl.constexpr, N: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr, PIPE: tl.constexpr):
    # Weight already has the FP16 value used as native MMA operand B. The
    # K-block order, split reduction and final FP16 conversion stay the same.
    pid = tl.program_id(0)
    ix = tl.program_id(1)
    ntiles_m = tl.cdiv(M, BM)
    ntiles_n: tl.constexpr = triton.cdiv(N, BN)
    group_m = pid // (8 * ntiles_n) * 8
    group_height = tl.minimum(ntiles_m - group_m, 8)
    tile_m = group_m + (pid % (8 * ntiles_n)) % group_height
    tile_n = (pid % (8 * ntiles_n)) // group_height
    m = tile_m * BM + tl.arange(0, BM)
    n = tile_n * BN + tl.arange(0, BN)
    k = ix * 128 + tl.arange(0, 128)
    a = A + (m % M)[:,None] * K + k[None,:]
    b = W + k[:,None] * N + n[None,:]
    total = tl.zeros((BM, BN), tl.float32)
    for block in tl.range(ix, K // 128, SPLIT, num_stages=PIPE):
        total = tl.dot(tl.load(a), tl.load(b), acc=total)
        a += SPLIT * 128
        b += SPLIT * 128 * N
    out = C + m[:,None] * N + n[None,:]
    if SPLIT > 1:
        tl.atomic_add(out, total.to(tl.float16), mask=m[:,None]<M, sem='relaxed', scope='gpu')
    else:
        tl.store(out, total.to(tl.float16), mask=m[:,None]<M)


def dense_dot(x, dense_kn, bm, bn, warps, stages):
    m,k = x.shape
    n = dense_kn.shape[1]
    split = max(1, k // 4096)
    out = x.new_zeros((m,n)) if split > 1 else x.new_empty((m,n))
    _dense_dot[(triton.cdiv(m,bm)*triton.cdiv(n,bn),split)](
        x,dense_kn,out,m,k,n,bm,bn,split,stages,num_warps=warps,num_stages=3)
    return out


def materialize_kn(qweight, scales, qzeros):
    """Use one 128-input group at a time to bound startup scratch memory."""
    k = qweight.shape[0]
    n = scales.shape[1]
    shifts = torch.tensor([0,16,4,20,8,24,12,28], dtype=torch.int32, device=qweight.device)
    result = scales.new_empty((k,n))
    for start in range(0, k, 128):
        group = start // 128
        q = ((qweight[start:start+128,:,None] >> shifts) & 15).reshape(128,n)
        z = ((qzeros[group,:,None] >> shifts) & 15).reshape(1,n)
        result[start:start+128] = (q-z).to(torch.float16) * scales[group]
    return result


def install():
    """Bind the new routes after the worker installs its frozen baseline."""
    import navigation_w4a16_repair_kernels as repair
    original_install = repair.install_for_model

    def install_for_model(model):
        historical_receipt = original_install(model)
        _install_loaded(model, historical_receipt)
        return historical_receipt

    repair.install_for_model = install_for_model


def _install_loaded(model, historical):
    from collections import Counter
    import lmdeploy.pytorch.backends.cuda.awq_modules as backend
    import navigation_w4a16_decode_blocked_20261205 as decode
    import navigation_w4a16_repair_kernels as repair
    from navigation_stage2_common import ROOT, read, digest

    assert historical['loaded_module_count'] == 144 and historical['frozen']
    assert not torch.cuda.is_current_stream_capturing()
    choice_path = ROOT/SELECTION_FILES[0]
    choice = read(choice_path)
    launch = read(model._fix_dir/'launch.json')
    assert launch['kernel_selection_sha256'][SELECTION_FILES[0]] == digest(choice_path)
    assert launch['model_weights_sha256'] == historical['model_weights_sha256']
    shapes = {(r['k'],r['n']):r for r in choice['groups'][model._method].values()}
    generator = torch.Generator(device='cuda').manual_seed(7)
    offsets, gates, warmed = {}, [], set()
    captured, prefills = set(), Counter()
    total_bytes = 0
    original_backend = backend.wq_gemm_forward
    with torch.inference_mode():
        for name,module in model._awq_objects.items():
            q,s,z = module.qweight,module.scales,module.qzeros
            geometry = (q.shape[0],s.shape[1])
            route = shapes[geometry]
            bn = route['decode'][0]
            new_weight = decode.repack(q,bn)
            assert torch.equal(new_weight.permute(1,0,2), q.reshape(geometry[0],geometry[1]//bn,bn//8))
            sample = torch.randn((1,geometry[0]), device=q.device, dtype=s.dtype, generator=generator)*.1
            reference = repair.precision_linear(sample,q,s,z)
            actual = decode.run(sample,new_weight,s,z,*route['decode'])
            assert torch.equal(actual,reference), 'Single-row comparison failed for '+name
            short_checked = False
            if geometry not in warmed and route['short_packed'] is not None:
                x = torch.randn((701,geometry[0]), device=q.device,dtype=s.dtype,generator=generator)*.1
                assert torch.equal(repair.precision_linear(x,q,s,z),
                                   tuned_packed(x,q,s,z,*route['short_packed'])), 'Short Prefill gate failed for '+name
                short_checked = True
            warmed.add(geometry)
            ptr = q.data_ptr()
            assert ptr not in offsets
            offsets[ptr] = (new_weight,route)
            size = new_weight.numel()*new_weight.element_size()
            total_bytes += size
            gates.append(dict(name=name,k=geometry[0],n=geometry[1],bytes=size,packed_words_equal=True,
                              decode_fp16_output_exact=True,short_prefill_shape_checked=short_checked))
    assert len(offsets)==144 and len(warmed)==4
    torch.cuda.synchronize()
    def reject_compile(*args,**kwargs):
        raise RuntimeError('W4A16 candidate tried to compile an unprepared launch')
    decode._one.compile = reject_compile
    _packed.compile = reject_compile

    def dispatch(x,qweight,qzeros,scales,w_bit=4,group_size=128,bias=None,out_features=0):
        assert w_bit==4 and group_size==128 and out_features==scales.shape[1] and x.dtype==torch.float16
        ptr = qweight.data_ptr()
        packed,route = offsets[ptr]
        flat = x.flatten(0,-2).contiguous()
        context = model.ctx_mgr.current_context()
        if context.is_decoding:
            assert flat.shape[0]==1
            if torch.cuda.is_current_stream_capturing():
                captured.add(ptr)
            y = decode.run(flat,packed,scales,qzeros,*route['decode'])
        elif choice['short_min'] <= flat.shape[0] <= choice['short_max'] and route['short_packed'] is not None:
            prefills['short_tuned'] += 1
            y = tuned_packed(flat,qweight,scales,qzeros,*route['short_packed'])
        else:
            prefills['original'] += 1
            return original_backend(x,qweight,qzeros,scales,w_bit,group_size,bias,out_features)
        if bias is not None:
            y = y + bias
        y = y.reshape(x.shape[:-1]+(out_features,))
        return y.unsqueeze(0) if y.ndim==2 else y

    backend.wq_gemm_forward = dispatch
    original_flush = model._fix_flush

    def flush():
        if model._fix_steps:
            steps = model._fix_steps
            n_replay = sum(v['phase']=='decode' and v.get('execution_mode')=='replay' for v in steps)
            if n_replay:
                assert len(captured)==144, 'Graph did not traverse all 144 selected Decode projections'
            assert sum(prefills.values())==144*sum(v['phase']=='prefill' for v in steps)
            model._fix_write(f'w4a16_kernel_request_{model._fix_index:04d}.json',dict(
                index=model._fix_index,decode_modules_observed_at_graph_capture=len(captured),
                actual_decode_replays=n_replay,prefill_calls=dict(prefills)))
        prefills.clear()
        return original_flush()

    model._fix_flush = flush
    model._fix_write('w4a16_kernel_install.json',dict(algorithm=model._method,variant='blocked_w4_decode_and_short_prefill',
        selection_sha256=digest(choice_path),extra_resident_packed_bytes=total_bytes,
        extra_resident_packed_mib=total_bytes/(2**20),preserves_original_packed_buffers=True,
        activation_dtype='FP16',original_quantization_groups_and_zeros=True,projections=gates))
