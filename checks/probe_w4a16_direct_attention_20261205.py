"""Compare whole prefill attention (including KV write) at exact model geometry, 1 request with fresh KV."""
import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import random
import statistics
import subprocess
from types import SimpleNamespace

from navigation_stage2_common import ROOT,digest,write


def bench(out):
    import torch
    from lmdeploy.pytorch.backends.cuda.attention import TritonAttentionImpl, TritonAttentionMetadata
    from lmdeploy.pytorch.kernels.cuda import fill_kv_cache,flatten_kv_cache,flash_attention_fwd
    torch.manual_seed(7)
    rng=random.Random(7)
    impl=SimpleNamespace(block_sparse_size=1,v_head_size=128,alibi=False,sliding_window=-1,
                         scale=128**-.5,causal=True,logit_softcapping=0.,fill_kv_cache=fill_kv_cache,
                         flatten_kv_cache=flatten_kv_cache,flash_attention_fwd=flash_attention_fwd)
    rows=[]
    with torch.inference_mode():
        for m in (701,2815,696,2810):
            # Q/K are contiguous norm outputs; V is strided from fused QKV's last 8 heads.
            q=torch.randn(m,32,128,device='cuda',dtype=torch.float16)
            k=torch.randn(m,8,128,device='cuda',dtype=torch.float16)
            v=torch.randn(m,48,128,device='cuda',dtype=torch.float16)[:,40:48]
            offset=torch.tensor([0],device='cuda',dtype=torch.int32)
            length=torch.tensor([m],device='cuda',dtype=torch.int32)
            blocks=torch.randperm(64,device='cuda',dtype=torch.int32).view(1,-1)
            meta=TritonAttentionMetadata(is_decoding=False,block_offsets=blocks,q_start_loc=offset,
                                         q_seqlens=length,kv_start_loc=offset,kv_seqlens=length,
                                         kv_flatten_size=m)
            cache_k=q.new_empty(64,64,8,128)
            cache_v=torch.empty_like(cache_k)
            def native():
                return TritonAttentionImpl.forward(impl,q,k,v,cache_k,cache_v,meta)
            def fill():
                fill_kv_cache(k,v,cache_k,cache_v,offset,length,kv_seq_length=length,max_q_seq_length=m,
                              block_offsets=blocks,quant_policy=0)
            def direct_native():
                fill()
                # Original flash kernel documents an extra guard block. Bind it explicitly.
                pad=((m+63)//64+1)*64
                pk=q.new_empty((pad,8,128)); pv=q.new_empty((pad,8,128))
                pk[:m].copy_(k);pv[:m].copy_(v)
                pk[m:].zero_();pv[m:].zero_()
                return flash_attention_fwd(q,pk,pv,torch.empty_like(q),offset,length,offset,length,
                                           max_seqlen=m,sm_scale=impl.scale,causal=True,kv_layout='shd')
            def torch_flash():
                fill()
                output=torch.ops.aten._scaled_dot_product_flash_attention(
                    q.transpose(0,1)[None],k.transpose(0,1)[None],v.transpose(0,1)[None],
                    0.,True,False,scale=impl.scale)[0]
                return output[0].transpose(0,1).contiguous()
            ops={'native':native,'direct_native_padded':direct_native,'torch_flash_direct':torch_flash}
            expected=native()
            row=dict(m=m,input_geometry=[32,8,128],variants={})
            for name,fn in list(ops.items()):
                try:
                    y=fn()
                    err=y.float()-expected.float()
                    row['variants'][name]=dict(exact=torch.equal(y.view(torch.int16),expected.view(torch.int16)),
                                               max_abs=float(err.abs().max()),relative_l2=float(err.norm()/expected.norm()))
                    fn()
                except RuntimeError as e:
                    row['variants'][name]=dict(rejected=str(e))
                    del ops[name]
            times={name:[] for name in ops}
            keys=list(ops)
            for _ in range(9):
                rng.shuffle(keys)
                for key in keys:
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    for _ in range(4):ops[key]()
                    b.record();b.synchronize()
                    times[key].append(a.elapsed_time(b)/4)
            for key,vals in times.items():
                row['variants'][key].update(median_ms=statistics.median(vals),samples_ms=vals)
            print(m,{k:(v.get('median_ms'),v.get('exact'),v.get('max_abs')) for k,v in row['variants'].items()},flush=True)
            rows.append(row)
            write(out/'measurements.json',rows,exclusive=False)
    write(out/'result.json',dict(status='complete',measurements=rows,source_sha256=digest(__file__)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'logs') and not out.exists()
    with ExitStack() as locks:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            h=locks.enter_context((ROOT/name).open('a+'))
            fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                            '--format=csv,noheader'],text=True).strip()
        out.mkdir(parents=True)
        bench(out)


if __name__=='__main__':
    main()
