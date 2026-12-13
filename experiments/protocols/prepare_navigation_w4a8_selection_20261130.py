"""Derive explicit immutable runtime tables from retained microbench evidence."""
import argparse
import copy
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--representation',choices=['selected','packed','repacked_nk','expanded_kn','expanded_nk'],default='selected')
    p.add_argument('--dynamic',action='store_true')
    a=p.parse_args()
    r=json.loads(a.result.read_text(encoding='utf-8'))
    assert r['status']=='complete'
    if a.representation=='selected':
        shapes=copy.deepcopy(r['selection'])
    else:
        shapes=[]
        for item in r['search']:
            candidates=[c for c in item['candidates'] if c['config']['representation']==a.representation and 'timing' in c]
            assert candidates
            best=min(candidates,key=lambda c:c['timing']['p50_ms'])
            shapes.append(dict(projection=item['projection'],m=item['m'],k=item['k'],n=item['n'],config=best['config']))
    if a.dynamic:
        assert a.representation=='selected', 'Dynamic tables require held-out numerical confirmation of the selected route'
        for row in list(shapes):
            if row['m']==701:
                evidence=[v for v in r['numeric_validation'] if v['projection']==row['projection'] and v['m']==17]
                assert len(evidence)==3 and all(v['relative_l2']<=0.001 for v in evidence)
                extra=copy.deepcopy(row);extra['m']=17
                extra['configuration_origin']='701 selection; independently checked at M17 on layers0/18/35, not M17 speed tuned'
                shapes.append(extra)
    result=dict(algorithm=r['algorithm'],model_weights_sha256=r['model_weights_sha256'],kernel_sha256=r['kernel_sha256'],
                dispatch_policy='representative_17_701_2815' if a.dynamic else 'exact_measured_m',
                mandatory_prefill_m=[701,2815],shapes=shapes,source=str(a.result),
                same_quantization_recipe=True,requires_separate_validation=a.representation!='selected')
    assert not a.output.exists()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(a.output)

if __name__=='__main__':
    main()
