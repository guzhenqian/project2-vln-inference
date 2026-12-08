"""Temporary Windows wake request for this experiment, without power-policy edits."""
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

root = Path(__file__).resolve().parents[1]
run = root/'logs/navigation_quant_20261201'
api = ctypes.windll.kernel32.SetThreadExecutionState
api.argtypes = [ctypes.c_uint]
api.restype = ctypes.c_uint
assert api(0x80000001)
receipt = run/f'wake_{os.getpid()}.json'
record = dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
              maximum_hours=36, scope='Temporary system wake only; display sleep allowed; no power-policy changes')
receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
start = time.monotonic()
reason = '36h_bound'
try:
    while time.monotonic()-start < 36*3600:
        try:
            status = json.loads((run/'status.json').read_text(encoding='utf-8'))['status']
            if status in ('complete','failed','cancelled'):
                reason = status
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(15)
finally:
    api(0x80000000)
    record.update(released=True,reason=reason,finished_utc=datetime.now(timezone.utc).isoformat())
    receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
