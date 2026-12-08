"""Finish the in-flight four-case sweep, run the frozen reverse confirmation and publish its report."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from navigation_stage2_common import ROOT, digest, read
from run_navigation_latency_study_20261120 import utc
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save
from select_w4a16_pilot_confirmation_20261205 import RUN, OUT


STATE = RUN/'reverse_confirmation_queue_v1'
MEASUREMENT = 'checks/run_navigation_w4a16_latency_20261205.py'
LAST = 'combo0compact_visual_miss_wide_fast'
STEM = 'navigation_w4a16_next_pilot_20261205'
PYTHON = '/home/guzhenqian/.venvs/project2/bin/python'


def status(phase,**fields):
    save(STATE/'status.json',dict(phase=phase,updated_utc=utc(),supervisor_pid=os.getpid(),**fields))


def checked_stop():
    if (STATE/'stop.requested').exists():
        raise RuntimeError('Stopped by explicit local stop.requested flag')


def window(variant,algorithms,revision):
    return RUN/f"pilot4_{variant}_{'_'.join(algorithms)}_v{revision}"


def command(variant,algorithms,revision):
    if variant in ('baseline','cache','kernel','combined'):
        program,extra=MEASUREMENT,[]
    elif variant in ('cache_fast','visual_miss_wide_fast'):
        program,extra='checks/run_navigation_w4a16_latency_next_20261205.py',[]
    elif variant.startswith(('marlin','combo23')):
        program='checks/run_navigation_w4a16_candidate_pilot_20261205.py'
        extra=['--family','marlin' if variant.startswith('marlin') else 'combo23']
    elif variant.startswith(('combo0compact','combo12','fused36')):
        program='checks/run_navigation_w4a16_service_pilot_20261205.py'
        extra=['--family',variant.split('_')[0]]
    else:
        raise ValueError(variant)
    return [PYTHON,'-B','-u',program,*extra,'--stage','pilot4','--variant',variant,
            '--algorithms',*algorithms,'--revision',str(revision),'--execute']


def process_args(pid):
    try:
        return Path('/proc',str(pid),'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return []


def controller_alive(folder):
    file=folder/'ownership.json'
    if not file.exists():
        return False
    pid=read(file)['pid']
    args=process_args(pid)
    if not args:
        return False
    spec=read(folder/'protocol.json')
    expected=command(spec['variant'],spec['algorithms'],spec['revision'])
    # The original in-flight controller omitted its optional --revision 1 and
    # some launchers reorder --family and --stage. Validate values, not order.
    if expected[3] not in args or '--execute' not in args or '--stage' not in args or '--variant' not in args:
        return False
    if args[args.index('--stage')+1]!='pilot4' or args[args.index('--variant')+1]!=spec['variant']:
        return False
    revision=int(args[args.index('--revision')+1]) if '--revision' in args else 1
    if revision!=spec['revision'] or Path('/proc',str(pid),'cwd').resolve()!=ROOT:
        return False
    if '--algorithms' in args:
        position=args.index('--algorithms')+1
        return args[position:position+len(spec['algorithms'])]==spec['algorithms']
    return spec['algorithms']==['awq','gptq']


def clean_interrupted_attempt(folder):
    state=folder/'status.json'
    if not state.exists() or not read(state).get('current_attempt'): return
    attempt=(ROOT/read(state)['current_attempt']).resolve()
    assert attempt.is_relative_to(folder.resolve())
    for rec in sorted(attempt.glob('00_*/*_ownership.json')):
        info=read(rec)
        pid=info['pid']
        args=process_args(pid)
        if not args or os.getpgid(pid)!=info['group'] or info['group']!=pid: continue
        if rec.name=='service_ownership.json':
            marker=rec.parent/'service'
        elif rec.name=='navigation_ownership.json':
            marker=rec.parent/'navigation'
        else:
            continue
        if str(marker) not in args or Path('/proc',str(pid),'cwd').resolve()!=ROOT: continue
        print('Cleanup owned incomplete attempt',pid,marker,flush=True)
        os.killpg(pid,signal.SIGTERM)
        for _ in range(20):
            if not process_args(pid):break
            time.sleep(1)
        if process_args(pid) and os.getpgid(pid)==pid and str(marker) in process_args(pid):
            os.killpg(pid,signal.SIGKILL)


def wait_free(folder):
    while True:
        checked_stop()
        processes=subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-compute-apps=pid,process_name',
                                           '--format=csv,noheader'],text=True).strip()
        held=[]
        available=True
        try:
            for name in LOCKS:
                h=(ROOT/name).open('a+')
                held.append(h)
                fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            available=False
        finally:
            for h in held: h.close()
        if not processes and available: return
        status('waiting_for_gpu',run=folder.name,compute_processes=processes)
        time.sleep(10)


def verify_window(folder,algorithms):
    aggregate=read(folder/'result.json')
    assert aggregate['status']=='complete' and len(aggregate['windows'])==len(algorithms)
    for alg in algorithms:
        rec=read(folder/alg/'chunk01/accepted.json')
        path=(ROOT/rec['result_relative_to_root']).resolve()
        assert path.is_relative_to(folder.resolve()) and digest(path)==rec['sha256']
        result=read(path)
        assert result['case_count']==4 and rec['algorithm']==alg and rec in aggregate['windows']


def ensure_window(variant,algorithms,revision,phase):
    folder=window(variant,algorithms,revision)
    attempts=0
    while not (folder/'result.json').is_file():
        checked_stop()
        if controller_alive(folder):
            status(phase,run=folder.name,detail='following existing controller',child_pid=read(folder/'ownership.json')['pid'])
            time.sleep(8)
            continue
        if (folder/'result.json').exists():break
        previous=read(folder/'status.json') if (folder/'status.json').exists() else {}
        if previous.get('status')=='failed':
            error=previous.get('error','')
            allowed=('KeyboardInterrupt','Other GPU','GPU compute processes','Evaluator stalled','Service exited during evaluator',
                     'Service stopped before serving','Service startup timed out')
            if not any(msg.lower() in error.lower() for msg in allowed):
                raise RuntimeError(f'Previous {folder.name} needs diagnosis: {error}')
        assert attempts<2, f'Failed to recover {folder.name}; raw attempts retained'
        clean_interrupted_attempt(folder)
        wait_free(folder)
        cmd=command(variant,algorithms,revision)
        proc=subprocess.Popen(cmd,cwd=ROOT)
        status(phase,run=folder.name,child_pid=proc.pid,command=cmd)
        print('START',folder.name,utc(),flush=True)
        code=proc.wait()
        print('EXIT',folder.name,code,utc(),flush=True)
        attempts+=1
    verify_window(folder,algorithms)
    return folder


def checked_command(argv):
    checked_stop()
    subprocess.run([PYTHON,'-B','-u',*argv],cwd=ROOT,check=True)


def run():
    STATE.mkdir(exist_ok=True)
    with (STATE/'supervisor.lock').open('a+') as h:
        try: fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Already supervised',flush=True);return
        save(STATE/'ownership.json',dict(pid=os.getpid(),started_utc=utc(),source=digest(__file__)))
        try:
            ensure_window(LAST,['awq','gptq'],1,'finishing_last_first_round_candidate')
            if not OUT.exists():
                status('freezing_first_round_ranking')
                checked_command(['checks/select_w4a16_pilot_confirmation_20261205.py','--freeze'])
            frozen=read(OUT)
            chosen={a:frozen['models'][a]['winner'] for a in ('awq','gptq')}
            print('SELECTION',json.dumps(chosen),digest(OUT),utc(),flush=True)
            repeats=[]
            by_arm={}
            for alg,v in chosen.items():by_arm.setdefault(v,[]).append(alg)
            for v,groups in by_arm.items():
                repeats.append(ensure_window(v,groups,2,'confirming_selected_candidate'))
            repeats.append(ensure_window('baseline',['awq','gptq'],2,'confirming_original_baseline'))
            first=[RUN/('pilot4_'+r['variant']+'_awq_gptq_v1') for r in frozen['models']['awq']['ranking']]
            status('building_final_report',ranking_sha256=digest(OUT))
            cmd=['checks/summarize_navigation_w4a16_next_pilot_20261205.py','--output-stem',STEM]
            for p in first:cmd.extend(['--run',str(p)])
            for p in repeats:cmd.extend(['--repeat-run',str(p)])
            checked_command(cmd)
            outputs=[ROOT/'reports'/(STEM+'.'+extension) for extension in ('json','md')]
            assert all(p.stat().st_size>0 for p in outputs)
            report=read(outputs[0])
            assert set(report['reverse_order_retest']['methods'])==set(chosen)
            for k,g in report['reverse_order_retest']['methods'].items():assert g['retest_of']==chosen[k]
            status('complete',chosen=chosen,selection_sha256=digest(OUT),repeat_runs=[p.name for p in repeats],
                   reports={p.relative_to(ROOT).as_posix():digest(p) for p in outputs},completed_utc=utc())
            print('COMPLETE',utc(),flush=True)
        except BaseException as e:
            status('stopped' if (STATE/'stop.requested').exists() else 'failed',error=repr(e),traceback=traceback.format_exc())
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detach',action='store_true')
    args=parser.parse_args()
    if not args.detach:
        run();return
    STATE.mkdir(exist_ok=True)
    script=Path(__file__).resolve()
    with (STATE/'queue.log').open('a') as log, open(os.devnull) as inp:
        child=subprocess.Popen([PYTHON,'-B','-u',str(script)],cwd=ROOT,stdin=inp,stdout=log,stderr=subprocess.STDOUT,
                               start_new_session=True,close_fds=True)
    print('Detached local supervisor',child.pid,STATE,flush=True)


if __name__=='__main__':
    main()
