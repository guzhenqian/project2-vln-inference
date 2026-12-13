"""Independent SiLU/cache navigation with the v2 canonical epoch auditor; frozen v1 is retained.

The archived navigation runner supplies ownership, cleanup, natural request
timing and trajectory audits. A new service binding explicitly includes the
unaccepted cache extension; it does not pretend old fixed evidence validated
the cache. Every environment reset clears the CPU image cache via an epoch.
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
from types import SimpleNamespace

import run_navigation_w4a8_opt_navigation_20261130 as old
import run_navigation_w4a8_silu_fusion_fixed_20261204 as decode_fixed
from navigation_w4a8_silu_evidence_20261204 import DEFAULT_MICRO,micro_binding,fixed_binding,audit_install,audit_numeric,audit_request
from run_w4a8_decode_same100_20261204 import fixed_binding as gm_fixed_binding
from run_navigation_w4a8_decode_navigation_20261204 import coverage as decode_coverage
from navigation_stage2_common import ROOT, read, digest
from run_navigation_w4a8_vision_baseline_20261204 import save, stop, LOCKS, BASE, ORIGINAL


def scoped_save(path, value):
    value=copy.deepcopy(value)
    if Path(path).name=='case_manifest.json':
        value['scope']='20261204 exact SiLU/A8 plus selective visual cache and JPEG reuse, same paired roster and frozen GM16 Decode'
    if Path(path).name=='result.json' and isinstance(value,dict):
        value['quality_scope']='Exploratory paired combined-kernel/cache cohort; all navigation inputs, outputs, actions and trajectories are separately compared'
    save(path,value)


def silu_audit(directory,result):
    service=directory/'service'
    return dict(install=audit_install(service,'fused_silu_a8'),numerical_sources=audit_numeric(service,'fused_silu_a8'),
        requests=[audit_request(service,i,'fused_silu_a8') for i in range(4,result['timing_end_exclusive'])])


def phase_with_logits(service,begin,end):
    rows=[]
    for i in range(begin,end):
        timing=read(service/f'timing_{i:03d}.json');prefills=[r for r in timing['steps'] if r['phase']=='prefill'];dec=[r for r in timing['steps'] if r['phase']=='decode']
        assert len(prefills)==1
        pre=prefills[0];first=pre['timers']['logits']['cuda_interval_ms']
        rows.append(dict(index=i,prefill_language_with_logits_ms=pre['timers']['language']['cuda_interval_ms']+first,
            prefill_model_with_logits_ms=pre['timers']['model']['cuda_interval_ms']+first,
            decode_with_logits_ms=sum(r['timers']['model']['cuda_interval_ms']+r['timers']['logits']['cuda_interval_ms'] for r in dec),
            actual_decode_forwards=len(dec),source=(service/f'timing_{i:03d}.json').relative_to(ROOT).as_posix(),sha256=digest(service/f'timing_{i:03d}.json')))
    count=sum(r['actual_decode_forwards'] for r in rows)
    return dict(requests=rows,actual_decode_forwards=count,decode_with_logits_ms_per_actual_forward=sum(r['decode_with_logits_ms'] for r in rows)/count,
        scope='Prefill and Decode include their respective output-layer logits; model Prefill includes language Prefill; divisor is actual Decode forward count')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-result',help='Independent audited summary; raw baseline directory remains unchanged')
    parser.add_argument('--baseline',default='logs/navigation_w4a8_decode_20261204/navigation4_groupmajor_v1')
    parser.add_argument('--output',default='logs/navigation_w4a8_next_20261204/silu_cpu_jpeg4_awq_v1')
    parser.add_argument('--groups',nargs='+',choices=['awq','gptq'],default=['awq'])
    parser.add_argument('--cache-kind',choices=('cpu','gpu64'),default='cpu')
    parser.add_argument('--micro-evidence',default=DEFAULT_MICRO)
    parser.add_argument('--gm-fixed-awq',default='logs/navigation_w4a8_decode_20261204/gm_fixed_awq_reverse_v1')
    parser.add_argument('--gm-fixed-gptq',default='logs/navigation_w4a8_decode_20261204/gm_fixed_gptq_v1')
    parser.add_argument('--fixed-awq',default='logs/navigation_w4a8_next_20261204/silu_fixed_awq_abba_v1')
    parser.add_argument('--fixed-gptq',default='logs/navigation_w4a8_next_20261204/silu_fixed_gptq_abba_v1')
    parser.add_argument('--base-port',type=int,default=25810)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    import importlib
    service_name=f'serve_navigation_w4a8_silu_{args.cache_kind}_jpeg_20261204'
    service_module=importlib.import_module(service_name)
    audit_name=('run_navigation_w4a8_gm_selective_jpeg_next_20261204' if args.cache_kind=='cpu' else 'audit_navigation_w4a8_gm_gpu64_jpeg_v2_20261204')
    cache_audit=importlib.import_module(audit_name).cache_audit
    micro=micro_binding(args.micro_evidence)
    baseline=old.project_path(args.baseline); run=old.project_path(args.output)
    assert run.is_relative_to(ROOT/'logs/navigation_w4a8_next_20261204') and not run.exists()
    baseline_summary=old.project_path(args.baseline_result) if args.baseline_result else baseline/'result.json'
    source=read(baseline_summary); assert source['status']=='complete'
    manifest=old.navigation.verify_manifest(baseline/'manifest.json')
    assert len(manifest['episodes'])==4
    original=read(ORIGINAL/'protocol.json')
    sources={name:digest(ROOT/'checks'/name) for name in service_module.SOURCE_NAMES}
    sessions=[]; bindings=[]; controls=[]
    for algorithm in args.groups:
        control=next(r for r in source['sessions'] if r['session']['algorithm']==algorithm)
        previous=next(s for s in original['sessions'] if s['algorithm']==algorithm and s['arm']=='candidate')
        session=copy.deepcopy(previous)
        session.update(label=algorithm+'_silu_'+args.cache_kind+'_jpeg',service_entry='checks/'+service_name+'.py',
            extra_args=['--algorithm',algorithm,'--vision-cache','cpu','--selection',str(ROOT/session['selection']),'--silu-mode','fused_silu_a8','--micro-evidence',str(ROOT/micro['source'])])
        study=old.project_path(getattr(args,'fixed_'+algorithm))
        fusion=fixed_binding(study,algorithm)
        gm_path=old.project_path(getattr(args,'gm_fixed_'+algorithm))
        gm=gm_fixed_binding(gm_path,algorithm)
        assert fusion['model_weights_sha256']==gm['model_weights_sha256']==control['model_weights_sha256']
        assert fusion['actual_input_tensors']==read(gm_path/'result.json')['actual_input_tensors']
        binding=copy.deepcopy(control['fixed_evidence_binding'])
        binding.update(requested_engine=fusion['requested_engine'],effective_engine=fusion['effective_engine'],
            actual_input_tensors=fusion['actual_input_tensors'],silu_fixed_binding=fusion,gm_fixed_binding=gm,
            model_weights_sha256=fusion['model_weights_sha256'])
        binding.update(source_sha256=sources,baseline_audited_summary_source=baseline_summary.relative_to(ROOT).as_posix(),baseline_audited_summary_sha256=digest(baseline_summary),baseline_result_source=(baseline/control['directory']/'result.json').relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(baseline/control['directory']/'result.json'),
            new_extension_semantics='Pure GM four-cell and SiLU AB/BA fixed output gates bound separately; fusion requires36 actual MLP byte gates in each shape smoke, visual cache requires25 strict feature masks, JPEG native tensors are independently byte-gated; combined navigation output remains separately measured.')
        sessions.append(session); bindings.append(binding); controls.append(control)
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,case_count=len(manifest['episodes']),sessions=sessions,source_sha256=sources),ensure_ascii=False))
        return
    locks=[]; completed=[]; comparisons=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+'); locks.append(h); fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute is active: '+compute
        assert shutil.disk_usage(ROOT).free>=10*1024**3
        run.mkdir(parents=True)
        frozen={'checks/'+name:sha for name,sha in sources.items()}
        for p in (Path(__file__).resolve(),ROOT/'checks/run_navigation_vision_evaluator_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_silu_fusion_fixed_20261204.py',
                  Path(importlib.import_module(audit_name).__file__),
                  ROOT/'checks/run_navigation_w4a8_decode_navigation_20261204.py',
                  ROOT/'checks/run_navigation_w4a8_vision_baseline_20261204.py'):
            frozen[p.relative_to(ROOT).as_posix()]=digest(p)
        for name,sha in original['source_sha256'].items():
            assert digest(ROOT/name)==sha,'Backbone changed: '+name
            frozen[name]=sha
        for name,sha in frozen.items():
            dest=run/'source_snapshot'/name; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dest); assert digest(dest)==sha
        save(run/'manifest.json',manifest)
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),lock_paths=list(LOCKS)))
        save(run/'protocol.json',dict(created_utc=old.utc(),sessions=sessions,case_count=len(manifest['episodes']),
            source_sha256=frozen,baseline_result_source=baseline_summary.relative_to(ROOT).as_posix(),
            baseline_result_sha256=digest(baseline_summary),bindings=bindings,
            preregistered_quality_gate='Every paired episode: initial input, raw model output, primitive actions and complete semantic trajectory exact; no request/parser/truncation errors',
            speed_gate='Descriptive incremental improvement relative to the explicitly named paired baseline; any positive P50/P95 change is reported with same-input confirmation, not a new >10% requirement',
            cache_epoch='Written before every real environment reset, including warmups; no cross-episode reuse',
            numerical_semantics='Strict FP16 visual feature reuse with padding limited to MLP/merger output projections; native/copy/cold/allhit and25 masks all require byte equality of four feature tensors, no change to quantization or navigation policy'))
        original_popen=subprocess.Popen
        def popen(command,**kwargs):
            output=None
            if 'checks/run_navigation_precision_diagnostic.py' in command:
                command=list(command)
                i=command.index('checks/run_navigation_precision_diagnostic.py')
                command[i]='checks/run_navigation_vision_evaluator_20261204.py'
                output=Path(command[command.index('--output')+1])
                command+=['--cache-service-dir',str(output.parent/'service')]
            child=original_popen(command,**kwargs)
            if output is not None:
                save(output.parent/'evaluator_effective_command.json',dict(argv=command,pid=child.pid,
                    wrapper_only_change='Write epoch at each real env.reset; original evaluator.main and author policy unchanged'))
            return child
        old.subprocess=SimpleNamespace(Popen=popen,STDOUT=subprocess.STDOUT)
        old.save=scoped_save
        old.matched.checked_read=decode_fixed.checked_read
        old.candidate_coverage=decode_coverage
        original_inspect_answer=old.inspect_answer
        signal.signal(signal.SIGTERM,stop)
        for number,(session,binding,control) in enumerate(zip(sessions,bindings,controls)):
            save(run/'status.json',dict(status='running',current=session['algorithm'],completed=len(completed),updated_utc=old.utc()))
            expected_smokes=read(baseline/control['directory']/'input_warmups.json')
            smoke_position=[0]
            def inspect_paired_smoke(answer):
                gate=original_inspect_answer(answer)
                expected=expected_smokes[smoke_position[0]]['response']
                same=answer['choices'][0]['message']['content']==expected['choices'][0]['message']['content'] and answer['usage']==expected['usage']
                gate['paired_fresh_baseline_output_and_usage_equal']=same
                gate['passed']=gate['passed'] and same
                smoke_position[0]+=1
                return gate
            old.inspect_answer=inspect_paired_smoke
            result=old.run_session(run,number,session,manifest,binding,args)
            directory=run/result['directory']
            result['cache_audit']=cache_audit(directory,result)
            result['silu_audit']=silu_audit(directory,result)
            result['phases_with_logits']=phase_with_logits(directory/'service',4,result['timing_end_exclusive'])
            result['decode_install']=read(directory/'service/w4a8_decode_install.json')
            result['decode_repack']=read(directory/'service/w4a8_decode_repack.json')
            comparison=old.navigation.compare_trajectories(control['trajectory_evidence'],result['trajectory_evidence'])
            smoke_equal=[]
            for sample in (0,1):
                a=read(baseline/control['directory']/'input_warmups.json')[sample]['response']
                b=read(directory/'input_warmups.json')[sample]['response']
                smoke_equal.append(a['choices'][0]['message']['content']==b['choices'][0]['message']['content'] and a['usage']==b['usage'])
            quality=all(comparison[k] for k in ('all_initial_inputs_equal','all_actions_equal','all_model_outputs_equal','all_semantic_trajectories_equal')) and result['passed_stability'] and all(smoke_equal)
            comparison.update(algorithm=session['algorithm'],paired_quality_gate_passed=quality,natural_smoke_outputs_equal=smoke_equal,
                baseline_http_p50_s=control['request_median_s'],candidate_http_p50_s=result['request_median_s'],
                baseline_http_p95_s=control['request_p95_s'],candidate_http_p95_s=result['request_p95_s'],
                p50_reduction_percent=100*(1-result['request_median_s']/control['request_median_s']),
                p95_reduction_percent=100*(1-result['request_p95_s']/control['request_p95_s']))
            comparison['incremental_p50_and_p95_improvement_observed']=comparison['p50_reduction_percent']>0 and comparison['p95_reduction_percent']>0
            comparison['incremental_p50_improvement_observed']=comparison['p50_reduction_percent']>0
            result['paired_comparison']=comparison
            save(directory/'result.json',result); completed.append(result); comparisons.append(comparison)
            save(run/'completed.json',completed)
            for name,sha in frozen.items(): assert digest(ROOT/name)==sha,'Source changed during run: '+name
        save(run/'result.json',dict(status='complete',completed_utc=old.utc(),sessions=completed,comparisons=comparisons,
            all_quality_gates_passed=all(c['paired_quality_gate_passed'] for c in comparisons),
            all_incremental_p50_improved=all(c['incremental_p50_improvement_observed'] for c in comparisons)))
        save(run/'status.json',dict(status='complete',completed=len(completed),updated_utc=old.utc()))
        print(json.dumps(dict(status='complete',comparisons=comparisons),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(completed),updated_utc=old.utc()))
        raise
    finally:
        for h in reversed(locks): fcntl.flock(h,fcntl.LOCK_UN); h.close()


if __name__=='__main__': main()
