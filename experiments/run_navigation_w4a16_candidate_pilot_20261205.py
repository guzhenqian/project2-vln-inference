"""Four-case controller for independent W4A16 language and host-storage candidates."""
import argparse
from contextlib import ExitStack
import fcntl
from importlib import import_module
import os
from pathlib import Path
import shutil
import signal
import subprocess
import traceback

import run_navigation_w4a16_latency_20261205 as base
import run_navigation_w4a16_latency_next_20261205 as front
from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop


def supplemental(directory, result, family, variant):
    if family == 'marlin':
        from audit_w4a16_marlin_20261205 import audit_marlin
        records = {'marlin_audit': audit_marlin(directory,result)}
    elif family == 'combo23':
        from serve_navigation_w4a16_combo23_20261205 import audit_combo
        records = {'combo23_audit': audit_combo(directory,result)}
    else:
        from navigation_w4a16_host_shared_20261205 import audit_shared
        records = {'host_shared_audit': audit_shared(directory,result)}
    if variant in ('marlin','combo23'):
        return records
    if 'visual_miss' in variant:
        from audit_w4a16_visual_wide_20261205 import audit_wide_cache as cache_audit
        from navigation_w4a16_visual_miss_20261205 import audit_visual_miss
        records['visual_miss_audit'] = audit_visual_miss(directory,result)
    else:
        from run_navigation_w4a8_gm_selective_jpeg_next_20261204 import cache_audit
    cache = cache_audit(directory,result)
    for entry in cache['formal_request_receipts']:
        del entry['receipt']
    records.update(cache_audit=cache,fast_pixels_audit=front.audit_fast_pixels(directory,result))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',choices=('marlin','combo23','host_shared'),required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--stage',choices=('pilot4',),default='pilot4')
    parser.add_argument('--algorithms',nargs='+',choices=('awq','gptq'),default=['awq','gptq'])
    parser.add_argument('--base-port',type=int,default=26700)
    parser.add_argument('--startup-timeout',type=int,default=1200)
    parser.add_argument('--revision',type=int,default=1)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    candidate=import_module(f'serve_navigation_w4a16_{args.family}_20261205')
    variants=candidate.ARMS if hasattr(candidate,'ARMS') else candidate.VARIANTS
    assert args.variant in variants and args.revision>=1 and len(args.algorithms)==len(set(args.algorithms))
    front.ENTRY=base.ENTRY=Path(candidate.__file__).resolve()
    report,windows,sources,signature=front.plan(args,candidate)
    assert len(windows)==1 and len(windows[0]['episodes'])==4
    manifest=windows[0]
    frozen=signature['sha256']
    audit_sources=[Path(__file__).resolve()]
    if args.family=='marlin':
        audit_sources.append(ROOT/'checks/audit_w4a16_marlin_20261205.py')
    if 'visual_miss' in args.variant:
        audit_sources.append(ROOT/'checks/audit_w4a16_visual_wide_20261205.py')
    frozen.update({base.rel(p):digest(p) for p in audit_sources})
    run=base.RUN/f"pilot4_{args.variant}_{'_'.join(args.algorithms)}_v{args.revision}"
    if not args.execute:
        print(dict(status='cpu_verified',run=base.rel(run),cases=4,gpu_started=False))
        return
    signal.signal(signal.SIGTERM,stop)
    with ExitStack() as locks:
        for name in LOCKS:
            f=locks.enter_context((ROOT/name).open('a+'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.mkdir(exist_ok=True,parents=True)
        protocol=run/'protocol.json'
        if protocol.exists(): assert read(protocol)==signature, 'Changed protocol, choose a new revision'
        else: save(protocol,signature)
        save(run/'ownership.json',dict(pid=os.getpid(),locks=LOCKS,started_utc=base.utc()))
        for name in frozen:
            dest=run/'source_snapshot'/name
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/name,dest)
        front.check_hashes(frozen,run/'source_snapshot')
        all_receipts=[]
        for k,alg in enumerate(args.algorithms):
            folder=run/alg/'chunk01'
            accepted=folder/'accepted.json'
            if accepted.exists():
                rec=read(accepted)
                path=(ROOT/rec['result_relative_to_root']).resolve()
                assert path.is_relative_to(folder.resolve()) and digest(path)==rec['sha256']
                assert rec['episode_ids']==manifest['episodes'] and rec['variant']==args.variant and rec['algorithm']==alg
                front.check_hashes(rec['supplemental_audits'])
                all_receipts.append(rec)
                continue
            front.check_hashes(frozen)
            occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
            assert not occupied, occupied
            assert shutil.disk_usage(ROOT).free>=3*1024**3
            folder.mkdir(exist_ok=True,parents=True)
            n=1+max((int(p.name[7:]) for p in folder.glob('attempt*') if p.name[7:].isdigit()),default=0)
            attempt=folder/f'attempt{n:02d}'
            attempt.mkdir()
            status=dict(status='running',pid=os.getpid(),algorithm=alg,stage='pilot4',variant=args.variant,chunk=1,
                        current_attempt=base.rel(attempt),complete_windows=len(all_receipts),started_utc=base.utc())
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
                evidence={}
                for name,data in supplemental(path.parent,result,args.family,args.variant).items():
                    artifact=path.with_name(name+'.json')
                    save(artifact,data)
                    evidence[base.rel(artifact)]=digest(artifact)
                front.check_hashes(frozen)
                rec=dict(algorithm=alg,variant=args.variant,episode_ids=manifest['episodes'],
                         result_relative_to_root=base.rel(path),sha256=digest(path),supplemental_audits=evidence)
                save(accepted,rec)
                all_receipts.append(rec)
                save(run/'completed.json',all_receipts)
                print('COMPLETE',alg,args.variant,result['success_count'],flush=True)
            except BaseException as exc:
                status.update(status='failed',error=repr(exc),traceback=traceback.format_exc(),updated_utc=base.utc())
                save(run/'status.json',status)
                save(attempt/'failure.json',status)
                raise
        save(run/'result.json',dict(status='complete',windows=all_receipts,completed_utc=base.utc()))
        save(run/'status.json',dict(status='complete',completed_windows=len(all_receipts),completed_utc=base.utc()))


if __name__=='__main__':
    main()
