"""Screen one compressed W4 layout for both Prefill and Decode; validation uses layer 18."""
import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
from pathlib import Path
import random
import statistics
import subprocess
import traceback

from navigation_stage2_common import GROUPS, ROOT, digest, read, write
from probe_w4a16_centered_prefill_20261205 import PARTS


CONFIGS = ((128,64,128,4,2),(128,128,128,4,2),(64,64,128,4,2),(64,64,128,4,3),
           (64,128,128,4,2),(32,64,64,4,2),(32,128,64,4,2),(64,64,64,4,2),
           (128,128,64,8,3),(64,64,32,4,3),(64,32,64,2,2),(128,64,64,4,2))


def screen(method, selection, output):
    import torch
    from safetensors import safe_open
    from triton.runtime.errors import OutOfResources
    import navigation_w4a16_repair_kernels as old
    import navigation_w4a16_decode_blocked_20261205 as decode
    from navigation_w4a16_shared_layout_20261205 import linear
    from probe_w4a16_latency_kernel_20261205 import NATIVE,HISTORY

    table=read(NATIVE/HISTORY[method]/'service/repair_execution_audit.json')['frozen_launch_table']
    weight_path=ROOT/GROUPS[method]['model']/'model.safetensors'
    sha=digest(weight_path)
    assert table['algorithm']==method and table['model_weights_sha256']==sha
    old_configs={(item['k'],item['n']):item['configs'] for item in table['shapes']}
    decoder=selection['groups'][method]
    choices={}
    rows=[]
    rng=random.Random(7)
    torch.manual_seed(7)
    with safe_open(str(weight_path),framework='pt',device='cpu') as weights, torch.inference_mode():
        for layer in [0,18]:
            for label,parts in PARTS.items():
                qw,s,z=[torch.cat([weights.get_tensor(f'model.language_model.layers.{layer}.{part}.{suffix}')
                                   for part in parts],dim=1).cuda() for suffix in ('qweight','scales','qzeros')]
                k,n=qw.shape[0],s.shape[1]
                physical_bn=decoder[label]['decode'][0]
                repacked=decode.repack(qw,physical_bn)
                assert torch.equal(repacked.permute(1,0,2),qw.reshape(k,n//physical_bn,physical_bn//8))
                # A floating equality test treats +0/-0 as equal. Verify all
                # sixteen output bits for the independently frozen Decode route.
                m1config=old._config_from_kwargs(old_configs[k,n]['1'])
                vector_bits=[]
                for _ in range(8):
                    m1=torch.randn((1,k),device='cuda',dtype=torch.float16)*.1
                    expected=old._launch(m1,qw,s,z,old._native_jit,m1config)
                    actual=decode.run(m1,repacked,s,z,*decoder[label]['decode'])
                    vector_bits.append(int(torch.count_nonzero(expected.view(torch.int16)!=actual.view(torch.int16))))
                for typical in (701,2815):
                    m=typical if layer==0 else typical-5
                    x=torch.randn((m,k),device='cuda',dtype=torch.float16)*.1
                    config=old._config_from_kwargs(old_configs[k,n][str(typical)])
                    baseline=partial(old._launch,x,qw,s,z,old._generic_jit,config)
                    ref=baseline()
                    routes={'baseline':baseline}
                    records={}
                    # Another one-resident-layout path: reconstruct the exact
                    # original packed words into a small, reusable projection
                    # workspace, then launch the original native Prefill.
                    scratch=torch.empty_like(qw)
                    def scratch_native():
                        scratch.view(k,n//physical_bn,physical_bn//8).copy_(repacked.permute(1,0,2))
                        return old._launch(x,scratch,s,z,old._generic_jit,config)
                    scratch_exact=torch.equal(scratch_native().view(torch.int16),ref.view(torch.int16))
                    assert torch.equal(scratch,qw)
                    routes['scratch_native']=scratch_native
                    trials=CONFIGS if layer==0 else [choices[label,typical]]
                    for candidate in trials:
                        name='_'.join(map(str,candidate))
                        run=partial(linear,x,repacked,s,z,candidate)
                        try:
                            y=run()
                        except OutOfResources as exc:
                            records[name]=dict(exact=False,rejected=repr(exc))
                            continue
                        records[name]=dict(exact=torch.equal(y.view(torch.int16),ref.view(torch.int16)),
                                           max_abs=float((y.float()-ref.float()).abs().max()))
                        routes[name]=run
                    for run in routes.values():
                        for _ in range(3): run()
                    torch.cuda.synchronize()
                    timings={name:[] for name in routes}
                    order=list(routes)
                    for _ in range(9):
                        rng.shuffle(order)
                        for key in order:
                            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            a.record()
                            for j in range(3): routes[key]()
                            b.record();b.synchronize()
                            timings[key].append(a.elapsed_time(b)/3)
                    med={name:statistics.median(t) for name,t in timings.items()}
                    if layer==0:
                        exacts=[key for key,value in records.items() if value['exact']]
                        best=min(exacts or [key for key in records if key in med],key=med.get)
                        chosen=tuple(map(int,best.split('_')))
                        choices[label,typical]=chosen
                    else:
                        chosen=choices[label,typical]
                        best='_'.join(map(str,chosen))
                    row=dict(method=method,layer=layer,projection=label,k=k,n=n,rows=m,representative=typical,
                        selected=chosen,physical_packed_bn=physical_bn,bitwise=records[best]['exact'],
                        frozen_decode_different_fp16_words_per_vector=vector_bits,
                        scratch_native_exact=scratch_exact,scratch_native_workspace_bytes=scratch.numel()*scratch.element_size(),
                        source_weight_sha256=sha,quantized_words_reversible=True,
                        reduction_pct=100*(1-med[best]/med['baseline']),medians_ms=med,timings_ms=timings,numeric=records)
                    rows.append(row)
                    write(output/f'{method}_progress.json',rows,exclusive=False)
                    print(method,layer,label,m,chosen,round(row['reduction_pct'],2),row['bitwise'],flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    assert output.is_relative_to(ROOT/'logs') and not output.exists()
    selection=ROOT/'logs/navigation_w4a16_latency_20261205/kernel_v1_selection.json'
    with ExitStack() as stack:
        for name in ('tmp/navigation_repair_gpu.lock','logs/navigation_latency_study_20261120.lock'):
            fcntl.flock(stack.enter_context((ROOT/name).open('a+')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        output.mkdir(parents=True)
        protocol=dict(candidates=CONFIGS,selection_source=selection.relative_to(ROOT).as_posix(),
            selection_sha256=digest(selection),note='Hot Prefill microbenchmark with the same W4 bytes as the frozen Decode candidate. '
            'Select at layer 0 with 701/2815 rows; validate chosen routes on independent layer 18 at 696/2810. '
            'Eligibility checks output int16 views for exact FP16 bit patterns.',
            sources_sha256={p:digest(ROOT/'checks'/p) for p in (Path(__file__).name,
                'navigation_w4a16_shared_layout_20261205.py','navigation_w4a16_decode_blocked_20261205.py',
                'probe_w4a16_centered_prefill_20261205.py','probe_w4a16_latency_kernel_20261205.py','navigation_w4a16_repair_kernels.py')})
        write(output/'protocol.json',protocol)
        try:
            methods={m:screen(m,read(selection),output) for m in ('awq','gptq')}
            write(output/'result.json',dict(status='complete',protocol=protocol,methods=methods))
        except BaseException:
            write(output/'failure.json',dict(traceback=traceback.format_exc()))
            raise


if __name__=='__main__':
    main()
