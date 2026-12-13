"""Own the already-authorized sequential experiment handoff and checkpoint log.

This supervisor never stops or adopts a process launched elsewhere. Stage1 was
launched separately; stage2 is launched only after the formal same100 report.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/navigation_quant_20261201'
PYTHON = '/home/guzhenqian/.venvs/project2/bin/python'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    temp=path.with_name(path.name+'.supervisor.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def command(script,*args):
    cmd=[PYTHON,'-B','-u','checks/'+script,*args]
    print('START',script,utc(),flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)


def main():
    import fcntl
    lock=(RUN/'supervisor.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(RUN/'supervisor_ownership.json',dict(pid=os.getpid(),started_utc=utc()))
    reported=None
    while True:
        state=read(RUN/'status.json')
        if state['status']=='failed':
            restart_path=RUN/'checkpoint_restart.json'
            if restart_path.exists():
                restart=read(restart_path)
                if restart['status']=='restarting':
                    time.sleep(2)
                    continue
                if restart['status']=='resumed':
                    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(restart['resumed_utc'])).total_seconds()
                    if elapsed < 60 and Path('/proc',str(restart['new_pid'])).exists():
                        time.sleep(2)
                        continue
            raise RuntimeError('Stage1 failed; retained evidence, manual diagnosis required')
        if state['status']=='stage1_execution_complete':
            break
        if state.get('phase')=='stage1':
            current=ROOT/state['current_attempt']/('00_'+state['session'])/'navigation/progress.json'
            try:
                progress=read(current)
            except (FileNotFoundError,json.JSONDecodeError):
                progress={}
            snapshot=dict(stage='stage1',session=state['session'],chunk=state['chunk'],
                accepted_new_cases=state['accepted_new_cases'],
                current_completed_cases=progress.get('completed_episodes',0),
                current_episode=progress.get('current_episode'),current_step=progress.get('current_step'),
                updated_utc=utc(),note='Current chunk cases remain provisional until complete raw-evidence audit.')
            save(RUN/'live_progress.json',snapshot)
            identity=(state['session'],state['chunk'],progress.get('completed_episodes',0))
            if identity!=reported:
                print('PROGRESS',json.dumps(snapshot,ensure_ascii=False),flush=True)
                reported=identity
        time.sleep(10)
    command('summarize_navigation_quant_20261201.py')
    first=read(ROOT/'reports/navigation_w4a8_same100_20261201.json')
    assert first['status']=='complete' and len(first['groups'])==4
    assert all(group['case_count']==100 for group in first['groups'].values())
    save(RUN/'stage1_status.json',dict(status='complete',completed_utc=utc(),report='reports/navigation_w4a8_same100_20261201.json'))
    milestone=dict(status='complete',completed_utc=utc(),report='reports/navigation_w4a8_same100_20261201.json',
        groups={name:{key:group[key] for key in ('case_count','success_count','sr','spl','http_s','sampled_whole_card_peak_mib')} for name,group in first['groups'].items()},
        comparisons=first['comparisons'])
    save(RUN/'first_experiment_ready.json',milestone)
    print('FIRST_EXPERIMENT_READY',json.dumps({k:v for k,v in milestone.items() if k!='comparisons'},ensure_ascii=False),flush=True)
    save(RUN/'status.json',dict(status='running',phase='stage2',stage1_report=milestone['report'],updated_utc=utc()))
    command('run_navigation_precision_newsystem_20261201.py','--execute')
    command('summarize_navigation_precision_newsystem_20261201.py')
    second=read(ROOT/'reports/navigation_precision_newsystem_same100_20261201.json')
    assert second['status']=='complete' and len(second['groups'])==9
    assert all(group['case_count']==100 for group in second['groups'].values())
    save(RUN/'status.json',dict(status='complete',completed_utc=utc(),stage1_report=milestone['report'],
                              stage2_report='reports/navigation_precision_newsystem_same100_20261201.json'))
    print('ALL_EXPERIMENTS_COMPLETE',utc(),flush=True)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        save(RUN/'supervisor_failure.json',dict(error=repr(error),traceback=traceback.format_exc(),utc=utc()))
        # Do not interrupt an independently owned stage1 process on supervisor error.
        state=read(RUN/'status.json')
        if state.get('phase')=='stage2':
            save(RUN/'status.json',dict(status='failed',phase='stage2',error=repr(error),updated_utc=utc()))
        raise
