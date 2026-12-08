"""Crosscheck Marlin weight packing, startup error probes and graph replays for each formal request."""
import math
from collections import Counter

from navigation_stage2_common import ROOT,digest,read


def audit_marlin(directory,result):
    service=directory/'service'
    evidence=read(service/'w4a16_marlin_install.json')
    assert evidence['model_weights_sha256']==result['model_weights_sha256']
    assert evidence['quantization']==dict(weight_bits=4,activation_bits=16,group_size=128,
                                          integer_zero_points=True,fp32_reduce=True)
    assert digest(ROOT/evidence['compiled_library'])==evidence['compiled_library_sha256']
    assert evidence['trained_packed_weights_retained'] and len(evidence['projections'])==144
    groups=Counter((r['k'],r['n']) for r in evidence['projections'])
    assert groups=={(2560,6144):36,(4096,2560):36,(2560,19456):36,(9728,2560):36}
    assert len({p['name'] for p in evidence['projections']})==144
    assert all(p['all_packed_nibbles_verified']==p['k']*p['n'] and
               p['group_zeros_scales_verified']==p['k']*p['n']//128 and
               len(p['numeric_checks'])==3 for p in evidence['projections'])
    assert sum(p['incremental_bytes'] for p in evidence['projections'])==evidence['extra_resident_bytes']
    checks=[test for p in evidence['projections'] for test in p['numeric_checks']]
    assert all(math.isfinite(c['max_abs']) and math.isfinite(c['relative_l2']) for c in checks)
    per_request=[]
    total_replays=0
    for i in range(result['timing_navigation_first_actual_request'],result['timing_end_exclusive']):
        path=service/f'w4a16_marlin_request_{i:04d}.json'
        row=read(path)
        timing=read(service/f'timing_{i:03d}.json')
        assert row['index']==timing['index']==i
        decode=[s for s in timing['steps'] if s['phase']=='decode']
        assert all(s['rows']==1 and s['execution_mode']=='replay' for s in decode)
        assert row['actual_decode_replays']==len(decode) and row['captured_marlin_decode_projections']==144
        n_prefill=sum(s['phase']=='prefill' for s in timing['steps'])
        assert row['native_prefill_projections']==n_prefill*144
        total_replays+=len(decode)
        per_request.append(dict(index=i,source=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                                actual_decode_replays=len(decode),native_prefill_projections=n_prefill*144))
    assert total_replays>0 and len(per_request)==result['actual_model_calls']
    return dict(install_source=(service/'w4a16_marlin_install.json').relative_to(ROOT).as_posix(),
                install_sha256=digest(service/'w4a16_marlin_install.json'),
                extra_resident_mib=evidence['extra_resident_mib'],sampled_projection_vectors=len(checks),
                max_abs=max(c['max_abs'] for c in checks),max_relative_l2=max(c['relative_l2'] for c in checks),
                actual_decode_replays=total_replays,formal_request_receipts=per_request)
