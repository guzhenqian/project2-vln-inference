"""Freeze the paired gate/up implementation and the static combined memory budget before navigation."""
import argparse
from pathlib import Path

from navigation_stage2_common import ROOT,digest,read,write


RUN=ROOT/'logs/navigation_w4a16_latency_20261205'
CHOICES=dict(cublaslt=dict(backend='cublaslt'),cublaslt_compact=dict(backend='cublaslt',compact_output=True),
             fused_dense=dict(backend='fused',interleaved=False,config=[64,64,4,2]),
             fused_interleaved=dict(backend='fused',interleaved=True,config=[64,128,4,2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for method in ('awq','gptq'):
        p.add_argument('--'+method,required=True,choices=tuple(CHOICES))
    opts=p.parse_args()
    race=RUN/'gate_headtohead_v1/result.json'
    micro=RUN/'marlin_micro_v1/result.json'
    heads=read(race)['rows']
    m1=[r for r in read(micro)['measurements'] if r['method']=='awq' and r['layer']==18 and r['m']==1]
    assert len(m1)==4
    marlin_bytes=sum(r['repacked_storage_bytes'] for r in m1)*36
    sources=[race,micro,Path(__file__),ROOT/'checks/probe_w4a16_gate_headtohead_20261205.py']
    peaks={}
    groups={}
    for method in ('awq','gptq'):
        baseline=next((RUN/'pilot4_cache_fast_awq_gptq_v1'/method).glob('chunk01/attempt01/00_*/result.json'))
        sources.append(baseline)
        peaks[method]=read(baseline)['sampled_whole_card_peak_mib']
        name=getattr(opts,method)
        rows=[r for r in heads if r['method']==method]
        assert len(rows)==6 and all(r['exact'][name] and r['exact']['native_compact'] for r in rows)
        evidence=[dict(layer=r['layer'],m=r['m'],inclusive_down=r['inclusive_down'],native_ms=r['median_ms']['native'],
                       selected_ms=r['median_ms'][name],native_compact_ms=r['median_ms']['native_compact']) for r in rows]
        groups[method]=dict(selection=name,**CHOICES[name],timings=evidence)
    budget=dict(card_mib=12282,cache_fast_peaks_mib=peaks,hot_feature_count=64,hot_mib=375,
                marlin_bytes=marlin_bytes,reserve_mib=512,per_layer_mib=95)
    n=int((budget['card_mib']-max(peaks.values())-budget['hot_mib']-marlin_bytes/2**20-budget['reserve_mib'])//95)
    assert n==23 and marlin_bytes==1888727040
    common=dict(shape=[2560,19456],qualified_rows=[1759,3072],groups=groups,
                sources_sha256={s.resolve().relative_to(ROOT).as_posix():digest(s) for s in sources})
    write(RUN/'combo23_gate_selection_v1.json',dict(layers=list(range(n)),native_compact_layers=list(range(n,36)),
          memory_budget=budget,decode='Marlin U4/FP16',**common))
    full_budget={**budget,'marlin_bytes':0}
    assert max(peaks.values())+full_budget['hot_mib']+full_budget['reserve_mib']+36*95<full_budget['card_mib']
    write(RUN/'fused36_gate_selection_v1.json',dict(layers=list(range(36)),native_compact_layers=[],
          memory_budget=full_budget,decode='frozen native',**common))


if __name__=='__main__':
    main()
