"""Verify real request routing and startup numerical gates in first-generation W4A16 arms."""
import argparse
from collections import Counter
import json
from pathlib import Path

from navigation_stage2_common import ROOT, digest, read, write


def audit_result(path):
    result=read(path)
    assert result['status']=='complete'
    service=path.parent/'service'
    install=read(service/'w4a16_kernel_install.json')
    launch=read(service/'launch.json')
    assert launch['variant'] in ('kernel','combined')
    assert launch['kernel_selection_sha256']=={'logs/navigation_w4a16_latency_20261205/kernel_v1_selection.json':install['selection_sha256']}
    assert install['preserves_original_packed_buffers'] and install['activation_dtype']=='FP16'
    assert install['original_quantization_groups_and_zeros'] and len(install['projections'])==144
    assert all(p['packed_words_equal'] and p['decode_fp16_output_exact'] for p in install['projections'])
    assert install['extra_resident_packed_bytes']==sum(p['bytes'] for p in install['projections'])
    routes=Counter()
    ndecode=0
    receipts=[]
    for i in range(result['timing_navigation_first_actual_request'],result['timing_end_exclusive']):
        p=service/f'w4a16_kernel_request_{i:04d}.json'
        r=read(p)
        t=read(service/f'timing_{i:03d}.json')
        assert t['index']==i==r['index']
        decode=[s for s in t['steps'] if s['phase']=='decode']
        assert len(decode)>0 and all(s['execution_mode']=='replay' for s in decode)
        assert r['actual_decode_replays']==len(decode)
        assert r['decode_modules_observed_at_graph_capture']==144
        assert sum(r['prefill_calls'].values())==144
        assert set(r['prefill_calls']).issubset({'short_tuned','original'})
        routes.update(r['prefill_calls'])
        ndecode+=len(decode)
        receipts.append(dict(index=i,sha256=digest(p)))
    assert len(receipts)==result['actual_model_calls'] and ndecode==result['stage_summary']['actual_decode_forwards']
    return dict(result_source=path.relative_to(ROOT).as_posix(),result_sha256=digest(path),
        install_sha256=digest(service/'w4a16_kernel_install.json'),tested_projections=144,
        selection_sha256=install['selection_sha256'],additional_packed_weight_mib=install['extra_resident_packed_mib'],
        real_requests=len(receipts),actual_decode_forwards=ndecode,verified_decode_projections=144,
        prefill_projection_calls=routes,request_receipts=receipts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    assert run.is_relative_to(ROOT/'logs/navigation_w4a16_latency_20261205')
    accepted=read(run/'result.json')
    assert accepted['status']=='complete'
    windows=[]
    for item in accepted['windows']:
        path=ROOT/item['result_relative_to_root']
        assert digest(path)==item['sha256'] and path.resolve().is_relative_to(run)
        windows.append(audit_result(path))
    out=run/'kernel_execution_verified.json'
    write(out,dict(status='verified',windows=windows),exclusive=False)
    print(json.dumps([dict(requests=w['real_requests'],forwards=w['actual_decode_forwards'],
                           extra_packed_mib=w['additional_packed_weight_mib'],prefill=w['prefill_projection_calls'])
                      for w in windows]))
