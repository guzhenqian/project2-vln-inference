"""Independent group-major Decode adapter over the frozen expanded Prefill.

The first synthetic verification stays original; new M1 kernels are explicitly
warmed before genuine native graph capture. Receipts name the new route and
never pass it off as an original W4A8 graph.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from types import MethodType
import torch
from navigation_repair_runtime import NavigationRepairModel
from navigation_w4a8_opt_runtime_20261130 import W4A8OptimizedPrefillModel

MODES=('old_packed_mma','repacked_dp4a_bn16','groupmajor_dp4a_bn16')


def cache_snapshot():
    import navigation_w4a8_decode_gemv_20261204 as gemv
    import navigation_w4a8_decode_dp4a_20261204 as dp4a
    import navigation_w4a8_decode_groupmajor_20261204 as groupmajor
    values={}
    for jit in (gemv._gemv,dp4a._gemv_dp4a,groupmajor._gemv_groupmajor):
        keys=[]
        for device,entries in jit.cache.items():
            for key in entries:
                keys.append(hashlib.sha256((str(device)+':'+str(key)).encode()).hexdigest())
        values[jit.__name__]=dict(count=len(keys),key_sha256=sorted(keys))
    return values


class W4A8DecodeCandidateModel(W4A8OptimizedPrefillModel):
    def __init__(self,*args,**kwargs):
        self._decode_candidate_capture=Counter()
        self._decode_candidate_calls=Counter()
        self._decode_candidate_ready=False
        super().__init__(*args,**kwargs)

    def _precision_evidence(self):
        return dict(super()._precision_evidence(),decode_kernel='experimental same-recipe M1 route '+os.environ['PROJECT2_W4A8_DECODE_MODE'],
                    decode_original_graph_claim=False)

    def _prepare_opt(self):
        if os.environ['PROJECT2_W4A8_DECODE_MODE'].startswith(('repacked_dp4a','groupmajor_dp4a')):
            import navigation_w4a8_opt_kernels_20261130 as layout
            # Warm only the known lossless conversion geometries before the
            # inherited candidate freezes its JIT inventory. Do not retain this
            # extra packed table alongside the complete INT8 Prefill cache.
            seen=set()
            with torch.inference_mode():
                for module in self._awq_objects.values():
                    key=(module.qweight.shape[0],module.scales.shape[1])
                    if key in seen:continue
                    prepared=layout.prepare_weight(module.qweight,module.scales,module.qzeros,'repacked_nk')
                    torch.cuda.synchronize()
                    del prepared
                    seen.add(key)
        super()._prepare_opt()

    def _repack_gpu_storage(self):
        import triton
        import navigation_w4a8_opt_kernels_20261130 as layout
        assert not torch.cuda.is_current_stream_capturing(), 'GPU storage cannot change inside graph capture'
        assert self._fix_execution_verified and self._opt_installed
        assert not self._decode_candidate_capture, 'Repack must precede the new Decode graph'
        self._decode_repacked={}
        rows=[]
        before=torch.cuda.memory_allocated()
        group_major=os.environ['PROJECT2_W4A8_DECODE_MODE'].startswith('groupmajor')
        with torch.inference_mode():
            for name,module in self._awq_objects.items():
                k,n=module.qweight.shape[0],module.scales.shape[1]
                original_weight_ptr=module.qweight.data_ptr()
                original_zero_bytes=module.qzeros.numel()*module.qzeros.element_size()
                temporary=torch.empty((n,k//8),dtype=torch.int32,device=module.qweight.device)
                zeros=torch.empty((k//128,n),dtype=torch.int8,device=module.qweight.device)
                # These exact conversion kernels were explicitly warmed before
                # parent freeze. This is still startup, not a formal request.
                layout._repack_nk[(triton.cdiv(n*(k//8),128),)](module.qweight,temporary,k,n,128,num_warps=4)
                layout._unpack_zeros[(triton.cdiv((k//128)*n,1024),)](module.qzeros,zeros,n,k//128,1024,num_warps=4)
                if group_major:
                    grouped=temporary.view(n,k//128,16).permute(1,0,2).contiguous()
                    # Comparing strided uint8 views performs no third weight
                    # allocation and checks every byte after inverse word permutation.
                    assert torch.equal(grouped.permute(1,0,2).view(torch.uint8),
                                       temporary.view(n,k//128,16).view(torch.uint8)), 'Group-major word roundtrip failed'
                    prepared_tensor=grouped
                    target_shape=(k//128,n,16)
                    target_layout='group_major'
                else:
                    prepared_tensor=temporary
                    target_shape=(n,k//8)
                    target_layout='repacked_nk'
                module.qweight.copy_(prepared_tensor.reshape_as(module.qweight))
                view=module.qweight.view(*target_shape)
                assert torch.equal(view.view(torch.uint8),prepared_tensor.view(torch.uint8)), 'Copy-back corrupted repacked bytes'
                assert module.qweight.data_ptr()==original_weight_ptr
                # Keep the archived Prefill Z pointer type int32. Expanded-NK
                # Prefill does not read Z; its shared Parameter/Tensor object
                # follows this same data update, releasing original zero bytes.
                module.qzeros.data=zeros.view(torch.int32)
                self._opt_prepared[(name,'expanded_nk')].zeros=module.qzeros
                self._decode_repacked[name]=layout.PreparedWeight(view,module.scales,zeros,k,n,target_layout,
                    zeros.numel()*zeros.element_size()-original_zero_bytes)
                rows.append(dict(module=name,k=k,n=n,weight_allocation_bytes=module.qweight.numel()*module.qweight.element_size(),
                    layout=target_layout,weight_shape=list(view.shape),weight_stride=list(view.stride()),
                    original_weight_pointer_retained=True,copy_back_bytes_exact=True,
                    groupmajor_word_roundtrip_bytes_exact=True if group_major else None,
                    original_zero_bytes=original_zero_bytes,new_zero_bytes=zeros.numel()*zeros.element_size(),
                    net_logical_resident_bytes=zeros.numel()*zeros.element_size()-original_zero_bytes))
                del prepared_tensor,temporary
                if group_major:del grouped
        torch.cuda.synchronize()
        assert len(rows)==144, 'Every quantized projection must receive the selected layout'
        self._decode_repack_receipt=dict(modules=rows,projection_count=len(rows),
            decode_layout='group_major' if group_major else 'repacked_nk',
            all_actual_weight_buffers_byte_verified=all(row['copy_back_bytes_exact'] for row in rows),
            all_groupmajor_word_roundtrips_byte_verified=all(row['groupmajor_word_roundtrip_bytes_exact'] for row in rows) if group_major else None,
            additional_logical_weight_bytes=sum(r['net_logical_resident_bytes'] for r in rows),
            allocated_before_bytes=before,allocated_after_bytes=torch.cuda.memory_allocated(),
            observed_allocated_delta_bytes=torch.cuda.memory_allocated()-before,
            disk_checkpoint_unchanged=True,original_weight_tensor_allocation_reused=True,
            original_gpu_packed_representation_retained=False,
            temporary_peak_policy='At most one projection NK temporary, one group-major temporary when selected, and one zero table; inverse byte comparison uses strided views; allocator reserved memory may persist.',
            precision='Exact whole-int32-word permutation from packed NK to [K/128,N,16] when selected; uint4 values unchanged; exact uint4 zeros widened to int8; scales shared unchanged.',
            fallback_policy='Old original-layout Decode and Prefill fallback are forbidden after repack.')
        self._fix_write('w4a8_decode_repack.json',self._decode_repack_receipt)

    def _install_dispatch(self):
        requested_mode=os.environ['PROJECT2_W4A8_DECODE_MODE']
        self._opt_setup_receipt=dict(self._opt_setup_receipt,
            decode_route='Overridden by experimental '+requested_mode+'; inspect w4a8_decode_install/execution receipts for actual capture',
            old_decode_graph_claim=False,prefill_backbone_receipt_only=True,
            original_weight_tensors_retained=not requested_mode.startswith(('repacked_dp4a','groupmajor_dp4a')),
            weight_memory_scope='additional_weight_bytes counts unchanged expanded Prefill cache only; Decode representation replacement/net bytes recorded separately')
        super()._install_dispatch()
        import navigation_w4a8_decode_gemv_20261204 as gemv
        import navigation_w4a8_decode_dp4a_20261204 as dp4a
        import navigation_w4a8_decode_groupmajor_20261204 as groupmajor
        from triton.runtime.jit import JITFunction
        mode=os.environ['PROJECT2_W4A8_DECODE_MODE']
        assert mode in MODES
        self._decode_mode=mode
        launch=json.loads((self._fix_dir/'launch.json').read_text(encoding='utf-8'))
        assert launch['decode_mode']==mode
        if mode.startswith(('repacked_dp4a','groupmajor_dp4a')):
            self._repack_gpu_storage()
        def perform(name,module,x):
            if mode=='old_packed_mma':
                import navigation_precision_repair_kernels as old
                return old.precision_linear(x,module.qweight,module.scales,module.qzeros,4,8)
            if mode.startswith('groupmajor_dp4a'):
                return groupmajor.linear(x,self._decode_repacked[name],16)
            if mode.startswith('repacked_dp4a'):
                return dp4a.linear(x,self._decode_repacked[name],int(mode.rsplit('bn',1)[1]))
            raise AssertionError('Unsupported Decode mode')
        warm=set()
        # The archived quantizer/reduction geometries were already warmed by the
        # original adapter. The candidate core JIT is separately warmed here.
        with torch.inference_mode():
            for name,module in self._awq_objects.items():
                k,n=module.qweight.shape[0],module.scales.shape[1]
                if (k,n) not in warm:
                    x=torch.zeros((1,k),device=module.qweight.device,dtype=torch.float16)
                    perform(name,module,x)
                    warm.add((k,n))
        torch.cuda.synchronize()
        self._decode_frozen_cache=cache_snapshot()
        previous=JITFunction.cache_hook
        def reject_new_compile(**kwargs):
            jit=getattr(kwargs.get('fn'),'jit_function',None)
            if jit in (gemv._gemv,dp4a._gemv_dp4a,groupmajor._gemv_groupmajor):
                raise RuntimeError('Frozen experimental Decode rejected a cold compilation')
            return previous(**kwargs) if previous is not None else False
        JITFunction.cache_hook=reject_new_compile
        for name,module in self._awq_objects.items():
            original=module.impl.forward
            def dispatch(impl,x,qweight,scales,qzeros,bias=None,all_reduce=False,group=None,
                         _name=name,_module=module,_original=original):
                context=self.ctx_mgr.current_context()
                assert context is not None
                if not context.is_decoding:
                    if mode.startswith(('repacked_dp4a','groupmajor_dp4a')):
                        flat=x.flatten(0,-2)
                        assert self._resolve(flat.shape[0],flat.shape[1],scales.shape[1]) is not None, 'Original packed fallback forbidden after lossless repack'
                    return _original(x,qweight,scales,qzeros,bias=bias,all_reduce=all_reduce,group=group)
                flat=x.flatten(0,-2).contiguous()
                assert flat.shape[0]==1 and not all_reduce and x.dtype==torch.float16, 'Only explicit M1 TP1 Decode is supported'
                self._decode_candidate_calls[_name]+=1
                if torch.cuda.is_current_stream_capturing():
                    self._decode_candidate_capture[_name]+=1
                output=perform(_name,_module,flat)
                if bias is not None:output=output+bias
                output=output.reshape(x.shape[:-1]+(impl.out_features,))
                impl.calls+=1
                return output.unsqueeze(0) if output.ndim==2 else output
            module.impl.forward=MethodType(dispatch,module.impl)
        self._decode_candidate_ready=True
        self._fix_write('w4a8_decode_install.json',dict(mode=mode,projection_count=144,warmed_shapes=sorted(warm),
            original_synthetic_forward_verified_before_install=True,
            capture_policy='Installed before subsequent native Decode CUDA Graph capture; first synthetic verification remains old.',
            weight_requantization=False,original_packed_weights_retained=not mode.startswith(('repacked_dp4a','groupmajor_dp4a')),
            additional_decode_weight_cache_bytes=self._decode_repack_receipt['additional_logical_weight_bytes'] if mode.startswith(('repacked_dp4a','groupmajor_dp4a')) else 0,
            reuses_existing_prefill_expanded_cache=mode.startswith('expanded'),
            prefill_unchanged=True,new_core_cache=self._decode_frozen_cache,
            decode_weight_layout='group_major' if mode.startswith('groupmajor') else 'repacked_nk' if mode.startswith('repacked') else 'original_packed',
            groupmajor_changes_only_physical_word_layout=mode.startswith('groupmajor'),
            all_decode_shapes_explicitly_m1=True,unsupported_decode_policy='raise; no silent fallback',
            scope='Startup installation receipt; actual graph capture is audited per request separately.'))

    def _fix_flush(self):
        if not self._fix_steps:
            return NavigationRepairModel._fix_flush(self)
        import navigation_w4a8_opt_kernels_20261130 as prefill
        index=self._fix_index
        steps=list(self._fix_steps)
        delta=self._opt_calls-self._opt_request_start
        prefill_rows=[step['rows'] for step in steps if step['phase']=='prefill']
        for m in prefill_rows:
            covered={name for (route,rows,name),count in delta.items() if route=='candidate_prefill' and rows==m and count==1}
            assert covered==self._opt_module_names,'Every Prefill projection must remain the frozen candidate'
        assert all(step['rows']==1 for step in steps if step['phase']=='decode')
        if any(step.get('execution_mode')=='replay' for step in steps):
            assert self._decode_candidate_ready and set(self._decode_candidate_capture)==self._opt_module_names
            assert all(count>=1 for count in self._decode_candidate_capture.values())
        assert prefill.snapshot()['cache_unchanged_since_freeze']
        assert cache_snapshot()==self._decode_frozen_cache
        receipt=dict(index=index,decode_mode=self._decode_mode,prefill_rows=prefill_rows,
            candidate_prefill_module_count=len({name for (route,_,name) in delta if route=='candidate_prefill'}),
            new_decode_capture_module_count=len(self._decode_candidate_capture),
            new_decode_capture_counts=dict(self._decode_candidate_capture),
            actual_decode_forwards=sum(step['phase']=='decode' for step in steps),
            graph_replay_does_not_increment_python_counters=True,old_decode_graph_claim=False,
            decode_fallback_calls=0,compile_cache_unchanged=True,
            source='Capture-time Python route verification plus actual native graph replay events')
        NavigationRepairModel._fix_flush(self)
        self._fix_write(f'w4a8_decode_execution_{index:03d}.json',receipt)
