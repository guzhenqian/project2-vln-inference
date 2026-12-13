"""Validate the packed-weight challenger on the identical four-case combined-system window."""
from collections import Counter,defaultdict
from pathlib import Path
import socket
import sys

from navigation_stage2_common import ROOT,digest,read
from probe_navigation_w4a4_packed_20261206 import PACKED
import serve_navigation_w4a4_pilot_20261206 as base_service


PRIMARY=base_service.SELECTION
original_files=base_service.files


def files(binding,arm):
    assert arm=='combined'
    sources,extras=original_files(binding,arm)
    for name in (Path(__file__).name,'navigation_w4a4_packed_decode_20261206.py','navigation_w4a8_decode_dp4a_20261204.py',
                 'probe_navigation_w4a4_packed_20261206.py','run_navigation_w4a4_pilot_20261206.py'):
        sources[name]=digest(ROOT/'checks'/name)
    for path in (PRIMARY,PACKED):
        extras[path.relative_to(ROOT).as_posix()]=digest(path)
    return sources,extras


def serve():
    import navigation_w4a4_kernel_runtime_20261206 as runtime
    base_install=runtime.install
    def install(directory,group,arm,selection):
        import torch
        from triton.runtime.jit import JITFunction
        from navigation_precision_repair_runtime import PrecisionRepairModel
        import navigation_w4a4_fast_20261206 as fast
        import navigation_w4a4_packed_decode_20261206 as packed
        assert selection==PACKED and arm=='combined'
        table=read(PACKED)
        assert table['original_selection_sha256']==digest(PRIMARY)
        native=fast.linear
        keys=fast.cache_keys
        captured=defaultdict(set)
        expected=Counter()
        measured={ (s['k'],s['n']) for s in table['models'][group]['shapes']
                   if s['m']==1 and s['config'] is not None and s['config'][0]==-2 }
        ready=False
        written=False
        def dispatch(x,weight,config):
            if config[0]!=-2:
                return native(x,weight,config)
            if torch.cuda.is_current_stream_capturing():
                captured[weight.k,weight.n].add(weight.weight.data_ptr())
            return packed.linear(x,weight,config)
        def cache():
            result=keys()
            result['packed_decode']=sorted(str(key) for entries in packed._packed_decode.cache.values() for key in entries)
            return result
        old_hook=JITFunction.cache_hook
        def guard(**kwargs):
            if ready and getattr(kwargs.get('fn'),'jit_function',None) is packed._packed_decode:
                raise RuntimeError('Unwarmed packed W4A4 Decode kernel')
            return old_hook(**kwargs) if old_hook else False
        JITFunction.cache_hook=guard
        fast.linear,fast.cache_keys=dispatch,cache
        base_install(directory,group,arm,selection)
        forward=PrecisionRepairModel.forward
        flush=PrecisionRepairModel._fix_flush
        def observe(model,*args,**kwargs):
            nonlocal ready
            first=not model._fix_execution_verified
            out=forward(model,*args,**kwargs)
            if first:
                for obj in model._awq_objects.values():
                    shape=(obj.qweight.shape[0],obj.scales.shape[1])
                    if shape in measured:
                        expected[shape]+=1
                ready=True
            return out
        def check(model):
            nonlocal written
            if model._fix_steps and not written:
                counts={shape:len(ptrs) for shape,ptrs in captured.items()}
                assert ready and counts==dict(expected)
                model._fix_write('w4a4_packed_capture.json',dict(selection_sha256=digest(PACKED),
                    original_selection_sha256=digest(PRIMARY),packed_dp4a_capture_modules=sum(counts.values()),
                    actual_capture_counts={f'{k}x{n}':v for (k,n),v in counts.items()},
                    prefill='packed W4 x A4 INT4 MMA where selected; see formal route counts',
                    decode='A4 values temporarily widened to signed bytes; signed DP4A with one group scale per 128 channels',
                    shared_packed_weight_for_prefill_and_decode=True))
                written=True
            return flush(model)
        PrecisionRepairModel.forward,PrecisionRepairModel._fix_flush=observe,check
    runtime.install=install
    base_service.files=files
    base_service.SELECTION=PACKED
    base_service.main()


def evaluate():
    import run_navigation_w4a4_pilot_20261206 as original
    selected=read(PACKED)['comparison']
    methods=[m for m in ('gptq','awq') if selected[m+'_w4a4']['selected_packed_shapes']]
    if not methods:
        print('Existing candidate retained on both checkpoints by the same-input screen.')
        return
    # Reuse the frozen evaluator, locks, request protocol and recovery unchanged.
    # Only the model service entry point and an ephemeral local port differ.
    launch=original.process.launch_proc
    def launch_service(command,directory,env,label):
        if label=='service':
            assert command[3]=='checks/serve_navigation_w4a4_pilot_20261206.py'
            command=[*command[:3],Path(__file__).relative_to(ROOT).as_posix(),'--serve',*command[4:]]
        return launch(command,directory,env,label)
    window=original.window
    def local_window(directory,group,arm,manifest,binding,sources,port):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0))
            port=probe.getsockname()[1]
        return window(directory,group,arm,manifest,binding,sources,port)
    original.files=files
    original.process.launch_proc=launch_service
    original.window=local_window
    sys.argv=[sys.argv[0],'--arms','combined','--revision','2','--models',*methods]
    original.main()


if __name__=='__main__':
    if '--serve' in sys.argv:
        sys.argv.remove('--serve')
        serve()
    else:
        evaluate()
