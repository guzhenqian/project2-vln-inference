"""One-time owned controller handoff after its first accepted20 checkpoint.

Activates controller recovery hardening without interrupting a measured batch.
No service, kernel, model, selection table, or navigation policy is changed.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/navigation_quant_20261201'
STATE=RUN/'checkpoint_restart.json'
CONTROLLER=ROOT/'checks/run_navigation_quant_20261201.py'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(data):
    temp=STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(STATE)


def identity(pid):
    proc=Path('/proc')/str(pid)
    args=(proc/'cmdline').read_bytes().split(b'\0')
    assert any(a.decode(errors='replace').endswith('checks/run_navigation_quant_20261201.py') for a in args)
    assert (proc/'cwd').resolve()==ROOT.resolve()
    return (proc/'stat').read_text().rsplit(')',1)[1].split()[19]


def main():
    import fcntl
    lock=(RUN/'checkpoint_restart.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if STATE.exists():
        raise FileExistsError('One-time restart already has a receipt; inspect it before any recovery')
    pid=read(RUN/'ownership.json')['controller_pid']
    born=identity(pid)
    record=dict(status='waiting_for_checkpoint',old_pid=pid,old_start_ticks=born,created_utc=now(),
        old_preflight=read(RUN/'preflight.json'),
        new_controller_sha256=hashlib.sha256(CONTROLLER.read_bytes()).hexdigest(),
        reason='Activate quality-failure retention, per-checkpoint selection freeze checks, and lock/signal recovery safeguards; inference unchanged')
    save(record)
    pointer=RUN/'stage1/awq_old_w4a8/chunk01/accepted.json'
    while not pointer.exists():
        assert identity(pid)==born
        assert read(RUN/'status.json')['status']=='running'
        time.sleep(.5)
    assert identity(pid)==born
    record.update(status='restarting',checkpoint_receipt=read(pointer),signal_utc=now())
    save(record)
    os.kill(pid,signal.SIGINT)
    deadline=time.monotonic()+120
    while Path('/proc',str(pid)).exists():
        assert time.monotonic()<deadline,'Owned controller did not exit after interrupt'
        time.sleep(.5)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    assert hashlib.sha256(CONTROLLER.read_bytes()).hexdigest()==record['new_controller_sha256']
    previous=RUN/'pre_checkpoint_controller_stop.json'
    previous.write_text(json.dumps(dict(status=read(RUN/'status.json'),
        failure=read(RUN/'failure.json')),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    console=RUN/'controller_resumed_console.log'
    with console.open('x') as output:
        child=subprocess.Popen(['/home/guzhenqian/.venvs/project2/bin/python','-B','-u',str(CONTROLLER),'--execute'],
            cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    record.update(status='resumed',new_pid=child.pid,resumed_utc=now())
    save(record)
    print('OWNED_CONTROLLER_RESUMED',child.pid,flush=True)
    result=child.wait()
    record.update(new_controller_exit_code=result,finished_utc=now())
    save(record)
    raise SystemExit(result)


if __name__=='__main__':
    main()
