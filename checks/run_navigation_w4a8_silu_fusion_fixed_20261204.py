"""Independent fresh GM16 baseline versus exact SiLU/A8 fusion, with paired AB and BA.

The archived fixed-input runner supplies actual input hashes, generated token
IDs, CUDA timing and owned service cleanup. New decode capture receipts are
audited separately and are never described as original W4A8 capture.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import traceback
from types import SimpleNamespace

import run_navigation_w4a8_opt_20261130 as old
from navigation_stage2_common import ROOT,read,digest
from navigation_w4a8_silu_evidence_20261204 import DEFAULT_MICRO,micro_binding,audit_install,audit_numeric,audit_request
import serve_navigation_w4a8_silu_fusion_20261204 as service_module
from run_navigation_w4a8_vision_baseline_20261204 import save,stop,LOCKS

fixed=old.fixed


def checked_read(path):
    value=read(path)
    if Path(path).name=='launch.json':
        effective=read(Path(path).with_name('effective_inprocess_engine.json'))
        assert effective['native_engine_observed'] and effective['executor_class'].endswith('UniExecutor')
        assert effective['model_class'].endswith('W4A8DecodeCandidateModel')
        for key,expected in old.ENGINE.items():
            assert value['engine'][key]==expected
            assert effective['effective_engine_config'][key]==expected
        assert effective['effective_engine_config']['enable_mp_engine'] is False
        assert value['recipe']['weight_bits']==4 and value['recipe']['activation_bits']==8
        assert value['recipe']['prefill_arm']=='candidate'
        install=read(Path(path).with_name('w4a8_decode_install.json'))
        assert install['projection_count']==144 and install['mode']==value['decode_mode']
        assert install['weight_requantization'] is False and install['prefill_gemm_unchanged'] is True
        assert install['prefill_unchanged']==(value['prefill_mode']=='original')
        assert value['decode_mode']=='groupmajor_dp4a_bn16'
        audit_install(Path(path).parent,value['prefill_mode'])
        repack=read(Path(path).with_name('w4a8_decode_repack.json'))
        assert repack['projection_count']==144 and repack['all_actual_weight_buffers_byte_verified']
        assert repack['all_groupmajor_word_roundtrips_byte_verified'] and repack['original_weight_tensor_allocation_reused']
        for name,sha in value['sources_sha256'].items():assert digest(ROOT/'checks'/name)==sha
    return value


def augment(result,directory):
    service=directory/'service'; launch=checked_read(service/'launch.json')
    samples=read(directory/'gpu_samples.json')
    memory=[float(r['value'].split(',')[0].strip()) for r in samples if 'value' in r]
    assert memory
    receipts=[];fusion_receipts=[]
    mode=launch['prefill_mode']
    numeric=audit_numeric(service,mode)
    for row in result['measurements']:
        i=row['index'];fusion_receipts.append(audit_request(service,i,mode));path=service/f'w4a8_decode_execution_{i:03d}.json';r=read(path)
        assert r['index']==i and r['candidate_prefill_module_count']==144 and r['new_decode_capture_module_count']==144
        assert r['actual_decode_forwards']==row['actual_decode_forwards']
        assert r['decode_fallback_calls']==0 and r['compile_cache_unchanged'] and not r['old_decode_graph_claim']
        assert r['decode_mode']==launch['decode_mode']
        timing=read(service/f'timing_{i:03d}.json');pre=timing['steps'][0];dec=timing['steps'][1:]
        first_logits=pre['timers']['logits']['cuda_interval_ms']
        row.update(prefill_language_with_logits_ms=pre['timers']['language']['cuda_interval_ms']+first_logits,
            prefill_model_with_logits_ms=pre['timers']['model']['cuda_interval_ms']+first_logits,
            decode_with_logits_total_ms=sum(s['timers']['model']['cuda_interval_ms']+s['timers']['logits']['cuda_interval_ms'] for s in dec),
            timing_source=(service/f'timing_{i:03d}.json').relative_to(ROOT).as_posix(),
            timing_sha256=digest(service/f'timing_{i:03d}.json'))
        receipts.append(dict(source=path.relative_to(ROOT).as_posix(),sha256=digest(path)))
    for key,cell in result['cells'].items():
        sample,tokens=map(int,key.split('_'))
        rows=[r for r in result['measurements'] if r['sample']==sample and r['tokens']==tokens]
        cell['decode_with_logits_ms_per_actual_forward']=sum(r['decode_with_logits_total_ms'] for r in rows)/sum(r['actual_decode_forwards'] for r in rows)
        for metric in ('prefill_language_with_logits_ms','prefill_model_with_logits_ms'):
            values=sorted(r[metric] for r in rows)
            cell['metrics'][metric]=dict(p50=fixed.quantile(values,.5),p95=fixed.quantile(values,.95))
    result.update(model_weights_sha256=launch['model_weights_sha256'],recipe=launch['recipe'],engine=launch['engine'],
        effective_execution=read(service/'effective_inprocess_engine.json'),sampled_whole_card_peak_mib=max(memory),
        memory_scope='Whole-card200ms sampler target during fixed session after readiness, includes excluded warmups and flush; distinct from navigation window',
        service_sources_sha256=launch['sources_sha256'],decode_execution_audit=dict(passed=True,receipts=receipts),
        decode_install=read(service/'w4a8_decode_install.json'),
        silu_audit=dict(mode=mode,install=audit_install(service,mode),numerical_sources=numeric,receipts=fusion_receipts))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm',choices=['awq','gptq'],required=True)
    p.add_argument('--modes',nargs='+',default=['original','fused_silu_a8'])
    p.add_argument('--output',required=True)
    p.add_argument('--micro-evidence',default=DEFAULT_MICRO)
    p.add_argument('--service-entry',default='checks/serve_navigation_w4a8_silu_fusion_20261204.py')
    p.add_argument('--cells',nargs='+',choices=['0_18','0_64','1_18','1_64'],default=['1_18'])
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--warmups',type=int,default=2)
    p.add_argument('--base-port',type=int,default=25140)
    p.add_argument('--idle-seconds',type=float,default=.2)
    p.add_argument('--startup-timeout',type=int,default=1200)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args();args.http_mode='nonstream'
    assert args.repeats>=2 and args.warmups>=1
    assert len(args.modes) in (2,4)
    assert all(set(args.modes[i:i+2])=={'original','fused_silu_a8'} for i in range(0,len(args.modes),2))
    run=old.project_path(args.output)
    assert run.is_relative_to(ROOT/'logs/navigation_w4a8_next_20261204') and not run.exists()
    selection=ROOT/f'logs/navigation_w4a8_opt_20261130/selection_{args.algorithm}_expanded_dynamic_v1.json'
    micro=micro_binding(args.micro_evidence)
    sessions=[dict(group=args.algorithm+'_w4a8',algorithm=args.algorithm,arm='candidate',label=args.algorithm+'_'+mode,
        model_name='navigation-repair-'+args.algorithm+'_w4a8',service_entry=args.service_entry,env={},decode_mode='groupmajor_dp4a_bn16',prefill_mode=mode,
        extra_args=['--algorithm',args.algorithm,'--selection',str(selection),'--decode-mode','groupmajor_dp4a_bn16','--silu-mode',mode,'--micro-evidence',str(ROOT/micro['source'])]) for mode in args.modes]
    payloads={s:json.loads(fixed.prepare_input(1.,s,'navigation')[-1]) for s in (0,1)}
    cells=[tuple(map(int,cell.split('_'))) for cell in args.cells]
    assert len(cells)==len(set(cells))
    if not args.execute:
        print(json.dumps(dict(status='cpu_checked',gpu_started=False,sessions=sessions),ensure_ascii=False));return
    locks=[];completed=[]
    try:
        for name in LOCKS:
            h=(ROOT/name).open('a+');locks.append(h);fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        assert not compute,'Other GPU compute: '+compute
        run.mkdir(parents=True)
        paths={ROOT/'checks'/name for name in service_module.SOURCE_NAMES}
        paths.update([Path(__file__).resolve(),Path(fixed.__file__).resolve(),Path(old.__file__).resolve(),ROOT/args.service_entry])
        sources={str(p.relative_to(ROOT).as_posix()):digest(p) for p in paths}
        for name,sha in sources.items():
            dst=run/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dst)
            assert digest(dst)==sha
        save(run/'ownership.json',dict(controller_pid=os.getpid(),created_utc=old.utc(),locks=list(LOCKS)))
        save(run/'protocol.json',dict(created_utc=old.utc(),sessions=sessions,cells=cells,repeats=args.repeats,warmups=args.warmups,
            idle_seconds_outside_http=args.idle_seconds,source_sha256=sources,selection_sha256=digest(selection),micro_binding=micro,
            scope='Fresh GM16 versus exact SiLU/A8 pairs; AB and BA each use their own newly measured baseline, never historical baselines; all selected cells must preserve Token IDs; a one-cell screen is not complete four-cell acceptance; no navigation SR/SPL',
            phases='Prefill and Decode each include their own output-layer logits; actual decode forwards are used as divisor'))
        fixed.read=checked_read
        fixed.threading=SimpleNamespace(Thread=threading.Thread,Event=old.SamplingEvent)
        signal.signal(signal.SIGTERM,stop)
        tensors={}
        for number,session in enumerate(sessions):
            save(run/'status.json',dict(status='running',current=session['label'],completed=len(completed),utc=old.utc()))
            result=fixed.run_session(run,number,session,args,payloads,cells,tensors)
            result=augment(result,run/result['directory']);save(run/result['directory']/'result.json',result)
            completed.append(result);save(run/'completed.json',completed)
            for name,sha in sources.items():assert digest(ROOT/name)==sha,'Source changed during fixed cohort: '+name
            for name,sha in result['service_sources_sha256'].items():assert digest(ROOT/'checks'/name)==sha
        comparisons=[]
        for pair_index in range(len(completed)//2):
            pair=completed[pair_index*2:pair_index*2+2]
            reference=next(r for r in pair if r['session']['prefill_mode']=='original')
            candidate=next(r for r in pair if r['session']['prefill_mode']=='fused_silu_a8')
            for key,a in reference['cells'].items():
                b=candidate['cells'][key]
                comparisons.append(dict(candidate='fused_silu_a8',baseline='original',cell=key,pair_index=pair_index,
                    order=[r['session']['prefill_mode'] for r in pair],baseline_directory=reference['directory'],candidate_directory=candidate['directory'],
                    baseline_http_p50_s=a['metrics']['http_total_s']['p50'],candidate_http_p50_s=b['metrics']['http_total_s']['p50'],
                    baseline_http_p95_s=a['metrics']['http_total_s']['p95'],candidate_http_p95_s=b['metrics']['http_total_s']['p95'],
                    baseline_prefill_language_with_logits_ms=a['metrics']['prefill_language_with_logits_ms']['p50'],candidate_prefill_language_with_logits_ms=b['metrics']['prefill_language_with_logits_ms']['p50'],
                    prefill_language_with_logits_reduction_percent=100*(1-b['metrics']['prefill_language_with_logits_ms']['p50']/a['metrics']['prefill_language_with_logits_ms']['p50']),
                    baseline_decode_with_logits_ms=a['decode_with_logits_ms_per_actual_forward'],candidate_decode_with_logits_ms=b['decode_with_logits_ms_per_actual_forward'],
                    all_repeated_outputs_equal=a['output_sequences_identical'] and b['output_sequences_identical'],
                    exact_output_tokens_equal=a['output_tokens']==b['output_tokens'],input_payload_equal=a['semantic_payload_sha256']==b['semantic_payload_sha256'],
                    p50_reduction_percent=100*(1-b['metrics']['http_total_s']['p50']/a['metrics']['http_total_s']['p50']),
                    p95_reduction_percent=100*(1-b['metrics']['http_total_s']['p95']/a['metrics']['http_total_s']['p95']),
                    decode_with_logits_reduction_percent=100*(1-b['decode_with_logits_ms_per_actual_forward']/a['decode_with_logits_ms_per_actual_forward'])))
        quality=all(c['all_repeated_outputs_equal'] and c['exact_output_tokens_equal'] and c['input_payload_equal'] for c in comparisons)
        save(run/'result.json',dict(status='complete',completed_utc=old.utc(),sessions=completed,comparisons=comparisons,
            actual_input_tensors=tensors,completed_cells=list(result['cells']),complete_four_cell_gate=set(result['cells'])=={'0_18','0_64','1_18','1_64'},fullmodel_output_gate='passed' if comparisons and quality else 'failed' if comparisons else 'unpaired'))
        save(run/'status.json',dict(status='complete',completed=len(completed),quality_gate=quality,utc=old.utc()))
        print(json.dumps(dict(status='complete',comparisons=comparisons),ensure_ascii=False),flush=True)
    except BaseException as error:
        if run.exists():
            save(run/'failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=old.utc()))
            save(run/'status.json',dict(status='failed',completed=len(completed),utc=old.utc()))
        raise
    finally:
        for h in reversed(locks):fcntl.flock(h,fcntl.LOCK_UN);h.close()


if __name__=='__main__':main()
