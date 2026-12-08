"""Temporary system wake while this specific evaluation controller is active."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

parser = argparse.ArgumentParser()
parser.add_argument('--run', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
run = args.run.resolve()
assert run.is_relative_to(root/'logs') and (run/'protocol.json').is_file()
kernel = ctypes.windll.kernel32
kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
kernel.SetThreadExecutionState.restype = ctypes.c_uint
assert kernel.SetThreadExecutionState(0x80000001), 'Temporary system wake request failed'
started = time.monotonic()
reason = '36_hour_maximum'
try:
    with (run/'temporary_wake_started.json').open('x', encoding='utf8') as out:
        json.dump(dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
            scope='System wake until this run ends, maximum36hours; display may sleep; no persistent power-setting changes'),out,indent=2)
    while time.monotonic()-started < 36*3600:
        try:
            state = json.loads((run/'status.json').read_text(encoding='utf8'))['status']
            if state in ('complete','failed','cancelled','validation_complete','partial_complete'):
                reason = state
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(30)
finally:
    kernel.SetThreadExecutionState(0x80000000)
    with (run/'temporary_wake_finished.json').open('w',encoding='utf8') as out:
        json.dump(dict(reason=reason,finished_utc=datetime.now(timezone.utc).isoformat(),released=True),out,indent=2)
