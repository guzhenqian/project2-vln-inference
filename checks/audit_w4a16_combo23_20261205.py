"""Validate both language routes and the memory budget for a formal four-episode window."""
import math
from collections import Counter

from navigation_stage2_common import ROOT,digest,read


def audit_combo(directory,result):
    service=directory/'service'
    setup_path=service/'w4a16_combo23_install.json'
    setup=read(setup_path)
    source=ROOT/setup['selection']
    choice=read(source)
    assert setup['selection_sha256']==digest(source)
    launch=read(service/'launch.json')
    assert launch['extra_sources_sha256'][setup['selection']]==digest(source)
    assert setup['weights_sha256']==result['model_weights_sha256'] and setup['original_w4_retained']
    assert [row['layer'] for row in setup['gate_layers']]==choice['layers']==list(range(23))
    assert all(r['rows_bitwise_equal_after_silu']==[2810,2815] and r['weight_bytes']==95*2**20
               for r in setup['gate_layers'])
    assert [r['layer'] for r in setup['compact_layers']]==choice['native_compact_layers']==list(range(23,36))
    assert all(r['rows_bitwise_equal_after_silu']==[2810,2815] and r['weight_bytes']==0 for r in setup['compact_layers'])
    gate=setup['active_gate_backend']
    selected=choice['groups'][setup['method']]
    assert selected['backend']==gate['backend']
    if gate['backend']=='cublaslt':
        assert (gate['id'],gate['tile'],gate['stages'],gate['workspace_bytes'])==(5,20,7,0)
        assert gate['compact_output']==selected.get('compact_output',False)
        assert digest(service/gate['binary'])==gate['binary_sha256']
    else:
        assert gate['config']==selected['config'] and gate['interleaved']==selected['interleaved']
    packed_path=service/'w4a16_marlin_install.json'
    marlin=read(packed_path)
    assert setup['marlin_install_sha256']==digest(packed_path)
    assert marlin['model_weights_sha256']==result['model_weights_sha256'] and marlin['trained_packed_weights_retained']
    assert marlin['quantization']==dict(weight_bits=4,activation_bits=16,group_size=128,
                                        integer_zero_points=True,fp32_reduce=True)
    assert digest(ROOT/marlin['compiled_library'])==marlin['compiled_library_sha256']
    assert marlin['compiled_library_sha256']==launch['extra_sources_sha256'][marlin['compiled_library']]
    entries=marlin['projections']
    assert len({e['name'] for e in entries})==144
    assert Counter((e['k'],e['n']) for e in entries)=={(2560,6144):36,(4096,2560):36,(2560,19456):36,(9728,2560):36}
    assert all(e['all_packed_nibbles_verified']==e['k']*e['n'] and
               e['group_zeros_scales_verified']==e['k']*e['n']//128 for e in entries)
    errors=[t for e in entries for t in e['numeric_checks']]
    assert len(errors)==432 and all(math.isfinite(r['max_abs']) and math.isfinite(r['relative_l2']) for r in errors)
    assert marlin['extra_resident_bytes']==choice['memory_budget']['marlin_bytes']
    assert marlin['extra_resident_bytes']+2185*2**20==setup['combined_bytes']
    assert result['sampled_whole_card_peak_mib']<=choice['memory_budget']['card_mib']
    actual_decode=actual_gate=actual_compact=0
    evidence=[]
    for i in range(result['timing_navigation_first_actual_request'],result['timing_end_exclusive']):
        timing=read(service/f'timing_{i:03d}.json')
        path=service/f'w4a16_combo23_request_{i:04d}.json'
        row=read(path)
        assert timing['index']==row['index']==i
        prefill=[s['rows'] for s in timing['steps'] if s['phase']=='prefill']
        decode=[s for s in timing['steps'] if s['phase']=='decode']
        assert all(s['rows']==1 and s['execution_mode']=='replay' for s in decode)
        assert row['actual_decode_replays']==len(decode) and row['captured_marlin_decode_projections']==144
        long_prefill=sum(1759<=m<=3072 for m in prefill)
        eligible=23*long_prefill
        assert row['compact_silu_after_native_gate']==13*long_prefill
        total=144*len(prefill)
        assert row['all_prefill_projections']==total and row['selected_dense_gate_projections']==eligible
        assert row['native_prefill_projections']==total-eligible
        actual_decode+=len(decode)
        actual_gate+=eligible
        actual_compact+=row['compact_silu_after_native_gate']
        evidence.append(dict(index=i,source=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                             prefill_rows=prefill,native_prefill_projections=total-eligible,
                             selected_gate_projections=eligible,native_gate_compact_silu=13*long_prefill,
                             decode_graph_replays=len(decode)))
    assert len(evidence)==result['actual_model_calls'] and actual_gate>0 and actual_decode>0
    return dict(setup_sha256=digest(setup_path),active_gate_backend=gate,combined_resident_mib=setup['combined_bytes']/2**20,
                actual_gate_projections=actual_gate,actual_native_gate_compact_silu=actual_compact,
                actual_decode_replays=actual_decode,
                max_decode_vector_relative_l2=max(r['relative_l2'] for r in errors),
                formal_request_receipts=evidence)
