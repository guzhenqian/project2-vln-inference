"""Fresh paired navigation after the new Decode full-model output gate.

Reuses archived ownership, evaluator, policy, timing and episode audit logic.
New Decode capture receipts are checked explicitly without an old-graph claim.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import traceback

import run_navigation_w4a8_opt_navigation_20261130 as old
import run_navigation_w4a8_decode_fixed_20261204 as fixed_study
from navigation_stage2_common import ROOT,read,digest
from run_navigation_w4a8_vision_baseline_20261204 import save,stop,LOCKS


def coverage(service,begin,end):
    rows=[]
    for index in range(begin,end):
        path=service/f'w4a8_decode_execution_{index:03d}.json';r=read(path)
        timing=read(service/f'timing_{index:03d}.json')
        assert r['index']==timing['index']==index
        assert r['candidate_prefill_module_count']==r['new_decode_capture_module_count']==144
        assert r['actual_decode_forwards']==sum(s['phase']=='decode' for s in timing['steps'])
        assert r['decode_fallback_calls']==0 and r['compile_cache_unchanged'] and not r['old_decode_graph_claim']
        rows.append(dict(index=index,source=path.relative_to(ROOT).as_posix(),sha256=digest(path)))
    return dict(passed=True,actual_requests=len(rows),all_candidate_prefill_projection_count=144,
        new_decode_graph_capture_projection_count=144,old_decode_graph_claim=False,decode_fallback_calls=0,requests=rows)


def scoped_save(path,value):
    value=copy.deepcopy(value)
    if Path(path).name=='case_manifest.json':
        value['scope']='20261204 same-case experimental exact-recipe Decode against fresh expanded W4A8 control'
    if Path(path).name=='result.json' and isinstance(value,dict):
        value['quality_scope']='Exploratory paired four-case validation; original natural navigation and unchanged W4A8 rules'
    save(path,value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups',nargs='+',choices=['awq','gptq'],default=['awq','gptq'])
    p.add_argument('--fixed-awq',default='logs/navigation_w4a8_decode_20261204/fixed_awq_v1')
    p.add_argument('--fixed-gptq',default='logs/navigation_w4a8_decode_20261204/fixed_gptq_v1')
    p.add_argument('--baseline',default='logs/navigation_w4a8_vision_reuse_20261204/baseline4_v1')
    p.add_argument('--decode-mode',default='repacked_dp4a_bn16')
    p.add_argument('--output',required=True)
    p.add_argument('--base-port',type=int,default=25140)
    p.add_argument('--startup-timeout',type=int,default=1200)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    run=old.project_path(args.output);base=old.project_path(args.baseline)
    assert run.is_relative_to(ROOT/'logs/navigation_w4a8_decode_20261204') and not run.exists()
    manifest=old.navigation.verify_manifest(base/'manifest.json')
    controls=read(base/'result.json');assert controls['status']=='complete'
    planned=[]
    for algorithm in args.groups:
        study=old.project_path(getattr(args,'fixed_'+algorithm));result=read(study/'result.json')
        assert result['status']=='complete' and result['fullmodel_output_gate']=='passed'
        comparisons=[r for r in result['comparisons'] if r['candidate']==args.decode_mode]
        assert len(comparisons)==4 and all(r['exact_output_tokens_equal'] and r['all_repeated_outputs_equal'] and r['input_payload_equal'] for r in comparisons)
        tested=next(s for s in result['sessions'] if s['session']['decode_mode']==args.decode_mode)
        assert all(c['n']>=10 for c in tested['cells'].values())
        for name,sha in tested['service_sources_sha256'].items():assert digest(ROOT/'checks'/name)==sha
        session=copy.deepcopy(tested['session']);session['label']=algorithm+'_'+args.decode_mode
        control=next(s for s in controls['sessions'] if s['session']['algorithm']==algorithm)
        assert tested['model_weights_sha256']==control['model_weights_sha256']
        binding=dict(study=study.relative_to(ROOT).as_posix(),result_sha256=digest(study/'result.json'),
            requested_engine=tested['engine'],effective_engine=tested['effective_execution']['effective_engine_config'],
            source_sha256=tested['service_sources_sha256'],model_weights_sha256=tested['model_weights_sha256'],
            actual_input_tensors=result['actual_input_tensors'],fullmodel_new_decode_output_gate='same-token IDs across all four fixed cells and repetitions',
            baseline_result_source=(base/control['directory']/'result.json').relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(base/control['directory']/'result.json'))
        planned.append((session,binding,control))
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,cases=len(manifest['episodes']),sessions=[s for s,_,_ in planned]),ensure_ascii=False));return
    locks=[];completed=[];comparisons=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+');locks.append(h);fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute: '+compute
        run.mkdir(parents=True)
        hashes={}
        for _,binding,_ in planned:hashes.update({'checks/'+n:sha for n,sha in binding['source_sha256'].items()})
        for p in (Path(__file__).resolve(),Path(fixed_study.__file__).resolve(),Path(old.__file__).resolve(),
                  ROOT/'checks/run_navigation_w4a8_vision_baseline_20261204.py'):
            hashes[p.relative_to(ROOT).as_posix()]=digest(p)
        for name,sha in hashes.items():
            dest=run/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest);assert digest(dest)==sha
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),locks=list(LOCKS)))
        save(run/'manifest.json',manifest)
        save(run/'protocol.json',dict(created_utc=old.utc(),sessions=[s for s,_,_ in planned],bindings=[b for _,b,_ in planned],source_sha256=hashes,
            baseline=(base/'result.json').relative_to(ROOT).as_posix(),baseline_sha256=digest(base/'result.json'),
            scope='Same frozen original four development cases; exact output/action/semantic trajectory gates; pure quantized Decode change',
            timing='Original real navigation HTTP, natural EOS, no added idle; whole-card200ms evaluator window unchanged'))
        old.save=scoped_save;old.candidate_coverage=coverage
        old.matched.checked_read=fixed_study.checked_read
        original_gate=old.inspect_answer
        signal.signal(signal.SIGTERM,stop)
        for number,(session,binding,control) in enumerate(planned):
            save(run/'status.json',dict(status='running',current=session['label'],completed=len(completed),utc=old.utc()))
            reference_smokes=read(base/control['directory']/'input_warmups.json');position=[0]
            def smoke_gate(answer):
                gate=original_gate(answer);expected=reference_smokes[position[0]]['response'];position[0]+=1
                same=answer['choices'][0]['message']['content']==expected['choices'][0]['message']['content'] and answer['usage']==expected['usage']
                gate['paired_natural_smoke_exact']=same;gate['passed']=gate['passed'] and same
                return gate
            old.inspect_answer=smoke_gate
            result=old.run_session(run,number,session,manifest,binding,args)
            directory=run/result['directory'];service=directory/'service'
            result['decode_install']=read(service/'w4a8_decode_install.json')
            result['decode_install_sha256']=digest(service/'w4a8_decode_install.json')
            if (service/'w4a8_decode_repack.json').exists():
                result['decode_repack']=read(service/'w4a8_decode_repack.json')
                result['decode_repack_sha256']=digest(service/'w4a8_decode_repack.json')
            compare=old.navigation.compare_trajectories(control['trajectory_evidence'],result['trajectory_evidence'])
            compare.update(algorithm=session['algorithm'],baseline_http_p50_s=control['request_median_s'],candidate_http_p50_s=result['request_median_s'],
                baseline_http_p95_s=control['request_p95_s'],candidate_http_p95_s=result['request_p95_s'],
                p50_reduction_percent=100*(1-result['request_median_s']/control['request_median_s']),
                p95_reduction_percent=100*(1-result['request_p95_s']/control['request_p95_s']))
            compare['paired_quality_gate_passed']=result['passed_stability'] and all(compare[k] for k in ('all_initial_inputs_equal','all_actions_equal','all_model_outputs_equal','all_semantic_trajectories_equal'))
            compare['primary_p50_target_passed']=compare['p50_reduction_percent']>10
            result['paired_comparison']=compare;save(directory/'result.json',result)
            completed.append(result);comparisons.append(compare);save(run/'completed.json',completed)
            for name,sha in hashes.items():assert digest(ROOT/name)==sha,'Source changed during cohort: '+name
        save(run/'result.json',dict(status='complete',completed_utc=old.utc(),sessions=completed,comparisons=comparisons,
            all_quality_gates_passed=all(c['paired_quality_gate_passed'] for c in comparisons)))
        save(run/'status.json',dict(status='complete',completed=len(completed),utc=old.utc()))
        print(json.dumps(dict(status='complete',comparisons=comparisons),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(completed),utc=old.utc()))
        raise
    finally:
        for h in reversed(locks):fcntl.flock(h,fcntl.LOCK_UN);h.close()


if __name__=='__main__':main()
