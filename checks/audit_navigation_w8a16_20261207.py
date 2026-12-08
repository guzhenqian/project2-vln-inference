"""Reconstruct W8A16 same-system original100, including actual request and memory evidence."""
from navigation_stage2_common import ROOT,read,digest
from serve_navigation_precision_newsystem_20261201 import legacy_binding,expected_sources
from run_navigation_precision_newsystem_20261201 import execution_gate,save
from summarize_navigation_w4a4_selected_same100_20261206 import original_arm
from summarize_w4a8_winner100_20261205 import checked_result,source,POLICY_FIELDS

RUN=ROOT/'logs/navigation_w8a16_20261207'
ROSTER=ROOT/'data/baseline/navigation_repair_20261112/original100.json'
BASE=ROOT/'reports/navigation_precision_newsystem_same100_20261201.json'
AUDIT=RUN/'original100_audit.json'


def build():
    roster=read(ROSTER)
    historical=read(BASE)
    assert historical['status']=='complete' and historical['roster']==roster['episodes'] and historical['roster_sha256']==digest(ROSTER)
    ids=dict(zip(roster['episodes'],roster['trajectory_ids'],strict=True))
    result={}
    for method in ('awq','gptq'):
        group=method+'_w8a16'
        b=legacy_binding(group)
        original=historical['groups'][group]
        assert original['recipe']==b['recipe'] and original['model_weights_sha256']==b['model_weights_sha256']
        seen=[]
        for batch in original['batches']:
            path=ROOT/batch['source']
            raw=checked_result(path,batch['source_sha256'])
            assert batch['session']['group']==group and batch['session']['arm']=='original'
            m=read(ROOT/batch['manifest_source'])
            assert digest(ROOT/batch['manifest_source'])==batch['manifest_sha256']==raw['manifest_sha256']
            assert all(m[k]==roster[k] for k in POLICY_FIELDS)
            assert all(ids[e]==t for e,t in zip(m['episodes'],m['trajectory_ids'],strict=True))
            assert not raw['infrastructure_errors'] and not raw['warmup_errors']
            for name,sha in batch['supporting_sources_sha256'].items():
                assert digest(ROOT/name)==sha,name
            execution_gate(path.parent/'service',b,expected_sources(b))
            seen.extend(m['episodes'])
        assert len(seen)==len(set(seen))==100 and set(seen)==set(ids)
        result[method]=original_arm(original,roster)
        print('AUDITED',method,result[method]['metrics']['requests'],flush=True)
    save(AUDIT,dict(status='complete',source=source(BASE),roster=source(ROSTER),groups=result))


if __name__=='__main__':
    build()
