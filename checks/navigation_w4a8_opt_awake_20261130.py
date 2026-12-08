"""Temporary system-wake request, released on this study's completion."""
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

run=Path(__file__).resolve().parents[1]/'logs/navigation_w4a8_opt_20261130'
state=run/'task_status.json'
receipt=run/f'wake_{os.getpid()}.json'
api=ctypes.windll.kernel32.SetThreadExecutionState
api.argtypes=[ctypes.c_uint];api.restype=ctypes.c_uint
assert api(0x80000001)
record=dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),maximum_hours=12,
            scope='Temporary system wake only; display sleep allowed; no power-policy changes')
receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
start=time.monotonic();reason='12h_bound'
try:
    while time.monotonic()-start<12*3600:
        try:
            status=json.loads(state.read_text(encoding='utf-8'))['status']
            if status in ('complete','failed','cancelled'):
                reason=status;break
        except (OSError,ValueError,KeyError):
            pass
        time.sleep(15)
finally:
    api(0x80000000)
    record.update(released=True,reason=reason,finished_utc=datetime.now(timezone.utc).isoformat())
    receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
