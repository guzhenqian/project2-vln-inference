"""Run a W4A16 service family's exported numerical and execution audit on the fixed four cases."""
import argparse
from contextlib import ExitStack
import fcntl
from importlib import import_module
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import traceback

import run_navigation_w4a16_latency_20261205 as base
import run_navigation_w4a16_latency_next_20261205 as front
from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop


def collect(directory, result, launch, method, family):
    records={family+'_audit':method(directory,result)}
    if 'vision_cache_contract' in launch:
        if 'visual_miss_contract' in launch:
            from navigation_w4a16_visual_miss_20261205 import audit_visual_miss
            records['visual_miss_audit']=audit_visual_miss(directory,result)
            if launch['jpeg_preprocess_contract']['slots']==200:
                from audit_w4a16_visual_wide_20261205 import audit_wide_cache as cache_audit
            else:
                from audit_navigation_w4a8_gm_gpu64_jpeg_v2_20261204 import cache_audit
        else:
            from run_navigation_w4a8_gm_selective_jpeg_next_20261204 import cache_audit
        cache=cache_audit(directory,result)
        for entry in cache['formal_request_receipts']:
            del entry['receipt']
        records['cache_audit']=cache
    if 'fast_pixel_contract' in launch:
        records['fast_pixels_audit']=front.audit_fast_pixels(directory,result)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--algorithms',nargs='+',choices=('awq','gptq'),default=['awq','gptq'])
    parser.add_argument('--stage',choices=('pilot4',),default='pilot4')
    parser.add_argument('--revision',type=int,default=1)
    parser.add_argument('--base-port',type=int,default=26770)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    assert re.fullmatch(r'[a-z][a-z0-9_]*',args.family)
    assert args.revision>=1 and len(set(args.algorithms))==len(args.algorithms)
    entry=ROOT/f'checks/serve_navigation_w4a16_{args.family}_20261205.py'
    candidate=import_module(entry.stem)
    assert Path(candidate.__file__).resolve()==entry
    arm_table=candidate.ARMS if hasattr(candidate,'ARMS') else candidate.VARIANTS
    assert args.variant in arm_table
    method=getattr(candidate,'audit_'+args.family)
    front.ENTRY=base.ENTRY=entry
    report,windows,sources,signature=front.plan(args,candidate)
    manifest=windows[0]
    assert len(windows)==1 and len(manifest['episodes'])==4
    frozen=signature['sha256']
    files=[Path(__file__).resolve(), Path(import_module(method.__module__).__file__).resolve()]
    if 'visual_miss' in args.variant:
        files.extend(ROOT/'checks'/name for name in ('audit_w4a16_visual_wide_20261205.py',
                       'audit_navigation_w4a8_gm_gpu64_jpeg_v2_20261204.py','run_navigation_w4a8_gm_gpu64_jpeg_next_20261204.py'))
    frozen.update({base.rel(p):digest(p) for p in files})
    run=base.RUN/f"pilot4_{args.variant}_{'_'.join(args.algorithms)}_v{args.revision}"
    if not args.execute:
        print(dict(status='cpu_verified',variant=args.variant,run=base.rel(run),cases=4,gpu_started=False))
        return
    signal.signal(signal.SIGTERM,stop)
    with ExitStack() as stack:
        for lock in LOCKS:
            f=stack.enter_context((ROOT/lock).open('a+'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.mkdir(parents=True,exist_ok=True)
        protocol=run/'protocol.json'
        if protocol.exists(): assert read(protocol)==signature, 'Changed protocol, choose a new revision'
        else: save(protocol,signature)
        save(run/'ownership.json',dict(pid=os.getpid(),started_utc=base.utc(),locks=LOCKS))
        for name in frozen:
            dst=run/'source_snapshot'/name
            if not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/name,dst)
        front.check_hashes(frozen,run/'source_snapshot')
        receipts=[]
        for k,alg in enumerate(args.algorithms):
            folder=run/alg/'chunk01'
            folder.mkdir(parents=True,exist_ok=True)
            accepted=folder/'accepted.json'
            if accepted.exists():
                rec=read(accepted)
                p=(ROOT/rec['result_relative_to_root']).resolve()
                assert p.is_relative_to(folder.resolve()) and digest(p)==rec['sha256']
                assert rec['episode_ids']==manifest['episodes'] and rec['algorithm']==alg and rec['variant']==args.variant
                front.check_hashes(rec['supplemental_audits'])
                receipts.append(rec)
                continue
            front.check_hashes(frozen)
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
            assert shutil.disk_usage(ROOT).free>=3*1024**3
            n=1+max((int(p.name[7:]) for p in folder.glob('attempt*') if p.name[7:].isdigit()),default=0)
            attempt=folder/f'attempt{n:02d}'
            attempt.mkdir()
            status=dict(status='running',stage='pilot4',variant=args.variant,algorithm=alg,chunk=1,pid=os.getpid(),
                        started_utc=base.utc(),current_attempt=base.rel(attempt),complete_windows=len(receipts))
            save(run/'status.json',status)
            print('START',alg,args.variant,base.rel(attempt),flush=True)
            try:
                port=args.base_port+k+(n-1)*32
                assert 1024<=port<=65535
                path,result=base.run_window(attempt,1,manifest,alg,args.variant,report['groups'][alg+'_w4a16'],
                                            sources,args,port)
                assert result['case_count']==4
                launch=read(path.parent/'service/launch.json')
                extras=candidate.extra_source_hashes(args.variant)
                assert launch['variant']==args.variant and launch['extra_sources_sha256']==extras
                front.check_hashes(extras,path.parent/'service/source_snapshot')
                audits={}
                for name,data in collect(path.parent,result,launch,method,args.family).items():
                    dst=path.with_name(name+'.json')
                    save(dst,data)
                    audits[base.rel(dst)]=digest(dst)
                front.check_hashes(frozen)
                rec=dict(algorithm=alg,variant=args.variant,episode_ids=manifest['episodes'],
                         result_relative_to_root=base.rel(path),sha256=digest(path),supplemental_audits=audits)
                save(accepted,rec)
                receipts.append(rec)
                save(run/'completed.json',receipts)
                print('COMPLETE',alg,args.variant,result['success_count'],flush=True)
            except BaseException as exc:
                status.update(status='failed',error=repr(exc),traceback=traceback.format_exc(),updated_utc=base.utc())
                save(attempt/'failure.json',status)
                save(run/'status.json',status)
                raise
        save(run/'result.json',dict(status='complete',windows=receipts,completed_utc=base.utc()))
        save(run/'status.json',dict(status='complete',completed_windows=len(receipts),completed_utc=base.utc()))


if __name__=='__main__':
    main()
