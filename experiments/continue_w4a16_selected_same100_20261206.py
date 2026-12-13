"""Keep each ten-case registration intact and verify Habitat's actual evaluation order against the baseline."""
from pathlib import Path
import os
import shutil
import subprocess
import traceback

import run_w4a16_selected_same100_20261206 as initial
from run_w4a16_selected_same100_20261206 import RUN, ROOT, base, collect, digest, front, read, save


def evaluate(model, ordinal, manifest, cfg, setup, args):
    variant, service, sources, extras, frozen = setup
    folder = RUN/model/model/f'chunk{ordinal:02d}'
    accepted = folder/'accepted.json'
    controller = Path(__file__).resolve()
    snap = RUN/model/'controller_revisions'/digest(controller)/controller.name
    if not snap.exists():
        snap.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(controller,snap)
    assert digest(snap)==digest(controller)
    if accepted.exists():
        rec = read(accepted)
        path = (ROOT/rec['result_relative_to_root']).resolve()
        assert path.is_relative_to(folder.resolve()) and digest(path)==rec['sha256']
        assert (rec['algorithm'],rec['variant'],rec['episode_ids'])==(model,variant,manifest['episodes'])
        front.check_hashes(rec['supplemental_audits'])
        return rec
    front.check_hashes(frozen)
    reference = cfg['batches'][ordinal-1]
    old = ROOT/reference['source']
    assert digest(old)==reference['source_sha256']
    ordered = [(str(e['episode_id']),str(e['trajectory_id'])) for e in read(old)['episodes']]
    registered = list(zip(map(str,manifest['episodes']),map(str,manifest['trajectory_ids']),strict=True))
    assert len(registered)==len(set(registered))==10 and sorted(registered)==sorted(ordered)
    first = folder/'attempt01'
    recover = model=='awq' and ordinal==1 and (first/'failure.json').is_file()
    if recover:
        failure = read(first/'failure.json')
        assert "assert [str(c['episode_id']) for c in result['episodes']]" in failure['traceback']
        attempt = first
    else:
        occupied = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        if occupied:
            raise RuntimeError(f'GPU is occupied: {occupied}')
        if shutil.disk_usage(ROOT).free < 3*1024**3:
            raise RuntimeError('Insufficient disk space for the next window')
        attempt_no = 1+max((int(p.name[7:]) for p in folder.glob('attempt[0-9]*')),default=0)
        attempt = folder/f'attempt{attempt_no:02d}'
        attempt.mkdir(parents=True)
    state = dict(status='auditing' if recover else 'running',algorithm=model,variant=variant,chunk=ordinal,
                 episodes=manifest['episodes'],attempt=base.rel(attempt),pid=os.getpid(),started_utc=base.utc())
    save(RUN/'status.json',state)
    print('AUDIT' if recover else 'START',model,ordinal,flush=True)
    try:
        if recover:
            path = attempt/f'00_{model}_w4a16_{variant}'/'result.json'
            result = read(path)
            assert result['status']=='complete' and not result['infrastructure_errors'] and not result['warmup_errors']
            front.check_hashes(result['step_files_sha256'])
            assert digest(path.parent/'navigation/gpu_samples.csv')==result['gpu_samples_sha256']
        else:
            base.ENTRY = Path(service.__file__).resolve()
            port = 27100 + ordinal*2 + int(model=='gptq') + 32*(attempt_no-1)
            path,result = base.run_window(attempt,ordinal,manifest,model,variant,cfg,sources,args,port)
        assert result['case_count']==10 and result['source_sha256']==sources
        assert result['model_weights_sha256']==cfg['model_weights_sha256']
        assert [(str(e['episode_id']),str(e['trajectory_id'])) for e in result['episodes']]==ordered
        recorded = read(path.parent/'case_manifest.json')
        assert recorded['episodes']==manifest['episodes'] and recorded['trajectory_ids']==manifest['trajectory_ids']
        launch = read(path.parent/'service/launch.json')
        assert launch['variant']==variant and launch['extra_sources_sha256']==extras
        front.check_hashes(extras,path.parent/'service/source_snapshot')
        family = initial.FAMILIES[model]
        audits = collect(path.parent,result,launch,getattr(service,'audit_'+family),family)
        evidence = {}
        for name,data in audits.items():
            dest = path.with_name(name+'.json')
            save(dest,data)
            evidence[base.rel(dest)] = digest(dest)
        front.check_hashes(frozen)
        rec = dict(algorithm=model,variant=variant,episode_ids=manifest['episodes'],evaluation_order=ordered,
                   controller_revision=base.rel(snap),controller_sha256=digest(snap),
                   result_relative_to_root=base.rel(path),sha256=digest(path),supplemental_audits=evidence)
        save(accepted,rec)
        print('ACCEPTED',model,ordinal,result['success_count'],result['actual_model_calls'],flush=True)
        return rec
    except BaseException as exc:
        state.update(status='interrupted',error=repr(exc),traceback=traceback.format_exc(),updated_utc=base.utc())
        save(attempt/'admission_failure.json',state)
        save(RUN/'status.json',state)
        raise


if __name__=='__main__':
    initial.run_window=evaluate
    initial.main()
