"""Validate the two frozen pilot winners on the original 100 episodes, in ten paired windows."""
import argparse
from contextlib import ExitStack
import fcntl
from importlib import import_module
from pathlib import Path
import os
import shutil
import signal
import subprocess
import traceback

import run_navigation_w4a16_latency_20261205 as base
import run_navigation_w4a16_latency_next_20261205 as front
from navigation_stage2_common import ROOT, digest, read
from run_navigation_w4a16_service_pilot_20261205 import collect
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop


RUN = ROOT / 'logs/navigation_w4a16_selected_same100_20261206'
SELECTION = base.RUN / 'pilot4_confirmation_selection_v1.json'
REPEAT = base.RUN / 'reverse_confirmation_queue_v1/status.json'
FAMILIES = dict(awq='marlin', gptq='combo0compact')


def prepare(model, selection, repeat):
    variant = selection['models'][model]['winner']
    family = FAMILIES[model]
    service = import_module(f'serve_navigation_w4a16_{family}_20261205')
    assert repeat['chosen'][model] == variant
    pilot_name = f'pilot4_{variant}_{model}_v2'
    assert pilot_name in repeat['repeat_runs']
    pilot = base.RUN / pilot_name
    accepted, = read(pilot / 'result.json')['windows']
    assert digest(ROOT / accepted['result_relative_to_root']) == accepted['sha256']
    front.check_hashes(accepted['supplemental_audits'])
    frozen = read(pilot / 'protocol.json')['sha256'].copy()
    front.check_hashes(frozen)
    sources = service.source_hashes(variant)
    extra = service.extra_source_hashes(variant)
    assert all(frozen['checks/'+k] == v for k, v in sources.items())
    assert all(frozen[k] == v for k, v in extra.items())
    for path in (Path(__file__).resolve(), SELECTION, REPEAT, pilot/'protocol.json',
                 ROOT/'checks/run_navigation_w4a16_service_pilot_20261205.py'):
        frozen[base.rel(path)] = digest(path)
    return variant, service, sources, extra, frozen


def register(directory, signature):
    protocol = directory / 'protocol.json'
    if protocol.exists():
        assert read(protocol) == signature, 'Frozen protocol changed'
    else:
        save(protocol, signature)
    for name in signature['sha256']:
        target = directory/'source_snapshot'/name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, target)
    front.check_hashes(signature['sha256'], directory/'source_snapshot')


def run_window(model, ordinal, manifest, cfg, setup, args):
    variant, service, sources, extras, frozen = setup
    folder = RUN/model/model/f'chunk{ordinal:02d}'
    acceptance = folder/'accepted.json'
    if acceptance.exists():
        rec = read(acceptance)
        raw = (ROOT/rec['result_relative_to_root']).resolve()
        assert raw.is_relative_to(folder.resolve()) and digest(raw) == rec['sha256']
        assert (rec['algorithm'],rec['variant'],rec['episode_ids']) == (model,variant,manifest['episodes'])
        front.check_hashes(rec['supplemental_audits'])
        return rec
    front.check_hashes(frozen)
    occupied = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    if occupied:
        raise RuntimeError(f'GPU is occupied: {occupied}')
    if shutil.disk_usage(ROOT).free < 3*1024**3:
        raise RuntimeError('Insufficient disk space for the next window')
    attempt_no = 1+max((int(p.name[7:]) for p in folder.glob('attempt[0-9]*')),default=0)
    attempt = folder/f'attempt{attempt_no:02d}'
    attempt.mkdir(parents=True)
    port = 27100 + 2*ordinal + int(model=='gptq') + 32*(attempt_no-1)
    state = dict(status='running',algorithm=model,variant=variant,chunk=ordinal,
                 episodes=manifest['episodes'],attempt=base.rel(attempt),pid=os.getpid(),started_utc=base.utc())
    save(RUN/'status.json',state)
    print('START',model,ordinal,variant,manifest['episodes'],flush=True)
    try:
        base.ENTRY = Path(service.__file__).resolve()
        path, result = base.run_window(attempt,ordinal,manifest,model,variant,cfg,sources,args,port)
        assert result['case_count'] == len(manifest['episodes']) == 10
        assert [str(c['episode_id']) for c in result['episodes']] == list(map(str,manifest['episodes']))
        launch = read(path.parent/'service/launch.json')
        assert launch['variant']==variant and launch['extra_sources_sha256']==extras
        front.check_hashes(extras,path.parent/'service/source_snapshot')
        family = FAMILIES[model]
        audits = collect(path.parent,result,launch,getattr(service,'audit_'+family),family)
        evidence = {}
        for name, data in audits.items():
            dest = path.with_name(name+'.json')
            save(dest,data)
            evidence[base.rel(dest)] = digest(dest)
        front.check_hashes(frozen)
        rec = dict(algorithm=model,variant=variant,episode_ids=manifest['episodes'],
                   result_relative_to_root=base.rel(path),sha256=digest(path),supplemental_audits=evidence)
        save(acceptance,rec)
        print('ACCEPTED',model,ordinal,result['success_count'],result['actual_model_calls'],flush=True)
        return rec
    except BaseException as exc:
        state.update(status='interrupted',error=repr(exc),traceback=traceback.format_exc(),updated_utc=base.utc())
        save(attempt/'failure.json',state)
        save(RUN/'status.json',state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--startup-timeout',type=int,default=1200)
    args = parser.parse_args()
    selection, repeat = read(SELECTION), read(REPEAT)
    assert repeat['phase']=='complete' and repeat['selection_sha256']==digest(SELECTION)
    front.check_hashes(repeat['reports'])
    report, windows = base.plan('same100')
    roster = read(base.REGISTER)
    ids = [e for manifest in windows for e in manifest['episodes']]
    assert len(ids)==len(set(ids))==100 and ids==roster['episodes']
    plans = {model:prepare(model,selection,repeat) for model in FAMILIES}
    if not args.execute:
        print('Validated', {model:plan[0] for model,plan in plans.items()}, 'on 10 windows of 10 episodes', flush=True)
        return
    signal.signal(signal.SIGTERM,stop)
    with ExitStack() as stack:
        for name in LOCKS:
            handle = stack.enter_context((ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(RUN/'ownership.json',dict(pid=os.getpid(),locks=LOCKS,started_utc=base.utc()))
        for model,(variant,_,_,_,frozen) in plans.items():
            register(RUN/model,dict(stage='same100',algorithms=[model],variant=variant,revision=1,
                     windows=[m['episodes'] for m in windows],sha256=frozen,
                     roster_sha256=digest(base.REGISTER),baseline_sha256=digest(base.REPORT),
                     reuse_audit_sha256=digest(base.OUT),selection_sha256=digest(SELECTION)))
        receipts = {model:[] for model in plans}
        for ordinal,manifest in enumerate(windows,1):
            for model,setup in plans.items():
                rec = run_window(model,ordinal,manifest,report['groups'][model+'_w4a16'],setup,args)
                receipts[model].append(rec)
                save(RUN/'completed.json',receipts)
        for model,accepted in receipts.items():
            assert [e for r in accepted for e in r['episode_ids']]==ids
            save(RUN/model/'result.json',dict(status='complete',windows=accepted,completed_utc=base.utc()))
        save(RUN/'status.json',dict(status='complete',cases={m:len(ids) for m in plans},completed_utc=base.utc()))


if __name__=='__main__':
    main()
