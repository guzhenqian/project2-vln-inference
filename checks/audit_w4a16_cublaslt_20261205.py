"""Verify the FP16 execution-cache setup and routes against each actual request's timed Prefill."""
from collections import Counter

from navigation_stage2_common import ROOT, digest, read


def audit_lt(directory, result):
    service = directory/'service'
    install = read(service/'w4a16_cublaslt_install.json')
    assert install['weights_sha256']==result['model_weights_sha256'] and install['original_packed_W4_retained']
    assert not install['runtime_autotune'] and install['workspace_bytes']==0 and install['range_rows']==[1759,3072]
    assert install['loaded_selected_projections']==len(install['projections'])==72
    assert len({p['name'] for p in install['projections']})==72 and install['extra_resident_mib']==4500
    assert Counter(tuple(p['shape']) for p in install['projections'])=={(2560,6144):36,(2560,19456):36}
    assert all(p['bitwise_equal_rows']==[2810,2815] for p in install['projections'])
    assert install['plans']=={'qkv':dict(id=21,tile=24,stages=9,split_k=1,reduction=0),
                              'gate_up':dict(id=5,tile=20,stages=7,split_k=1,reduction=0)}
    assert digest(service/'w4a16_cublaslt_frozen.so')==install['compiled_library_sha256']
    by_request,totals=[],Counter()
    for i in range(result['timing_navigation_first_actual_request'],result['timing_end_exclusive']):
        timing=read(service/f'timing_{i:03d}.json')
        path=service/f'w4a16_cublaslt_request_{i:04d}.json'
        row=read(path)
        assert row['index']==timing['index']==i
        lengths=[s['rows'] for s in timing['steps'] if s['phase']=='prefill']
        assert len(lengths)==row['prefill_forwards'] and lengths
        long=sum(1759<=m<=3072 for m in lengths)
        expected=dict(native=144*len(lengths)-72*long)
        if long:
            expected.update(gate_up=36*long,qkv=36*long)
        assert row['prefill_calls']==expected
        totals.update(expected)
        by_request.append(dict(index=i,source=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                               prefill_rows=lengths,routes=expected))
    assert len(by_request)==result['actual_model_calls'] and totals['gate_up']>0
    return dict(install=install,route_counts=dict(totals),formal_request_receipts=by_request)
