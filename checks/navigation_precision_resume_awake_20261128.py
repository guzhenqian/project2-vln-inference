"""Temporary Windows wake request for the explicitly authorized historical resume."""
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

run = Path(__file__).resolve().parents[1] / 'logs/navigation_precision_gptq_w8a16_resume_20261128/v1'
kernel = ctypes.windll.kernel32
kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
kernel.SetThreadExecutionState.restype = ctypes.c_uint
assert kernel.SetThreadExecutionState(0x80000001)
receipt = run / f'wake_{os.getpid()}.json'
record = dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(), maximum_hours=24,
    scope='Temporary system wake; display may sleep; no power policy changes')
receipt.write_text(json.dumps(record, indent=2), encoding='utf-8')
reason = '24h_bound'
started = time.monotonic()
try:
    while time.monotonic() - started < 24 * 3600:
        try:
            state = json.loads((run / 'status.json').read_text(encoding='utf-8'))['status']
            if state in ('complete', 'failed', 'cancelled'):
                reason = state
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(15)
finally:
    kernel.SetThreadExecutionState(0x80000000)
    record.update(released=True, reason=reason, finished_utc=datetime.now(timezone.utc).isoformat())
    receipt.write_text(json.dumps(record, indent=2), encoding='utf-8')
