"""Independent fixed-input check of graph versus eager for the original FP16+DART75."""
from contextlib import ExitStack
import fcntl
import hashlib
import json
import signal
import socket
import subprocess
import time

import run_navigation_combo_20261126 as combo
from run_navigation_w4a8_vision_baseline_20261204 import LOCKS, save, stop


def measure(folder, graph):
    label='fp16_dart75_validation'
    combo.GROUPS[label]=('fp16','dart')
    sess=combo.Session(folder/graph,label,graph)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0))
        sess.port=probe.getsockname()[1]
    plan=[dict(phase='measured',sample=s,tokens=n,repeat=0) for s,n in ((0,18),(1,18),(0,64),(1,64))]
    tail=dict(phase='flush',sample=0,tokens=18,repeat=0)
    try:
        sess.start(plan+[tail])
        rows=[sess.request(spec) for spec in plan]
        sess.request(tail)
        save(sess.directory/'requests.json',rows)
        traces={t['request_index']:t for p in sess.service.glob('prefill_*.json') if (t:=combo.read(p)).get('request_index',-1)>=0}
        result=[]
        for i,row in enumerate(rows):
            t=traces[i]
            timing=combo.read(sess.service/f'timing_{i:03d}.json')
            assert t['actual_mode']=='dart' and t['prune_before_layer_index']==2 and t['awq_execution'] is None
            assert t['weight_dtype']=='float16' and t['keep_ratio']==.75 and t['complete_prefill']
            assert t['original_image_tokens']==300*t['image_count'] and t['retained_image_tokens_per_image']==[225]*t['image_count']
            assert t['upper_layer_kv_length']==t['lower_layer_kv_length']-t['removed']
            assert len(timing['steps'])>1 and all(s['phase']=='decode' and s['execution_mode']==('replay' if graph=='on' else 'eager') for s in timing['steps'][1:])
            kept=t.get('kept_original_positions_sha256')
            if kept is None:
                kept=hashlib.sha256(json.dumps(t['kept_original_positions']).encode()).hexdigest()
            assert len(row['output_tokens'])==plan[i]['tokens']
            result.append(dict(sample=plan[i]['sample'],tokens=row['output_tokens'],kept_positions_sha256=kept,
                               original_len=t['original_length'],retained_len=t['retained_length']))
        save(sess.directory/'evidence.json',result)
        return result
    finally:
        sess.close()


def main():
    folder=combo.ROOT/'logs/navigation_fp16_dart75_opt_20261207/fixed_graph_reference'
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for name in LOCKS:
            handle=stack.enter_context((combo.ROOT/name).open('a+'))
            fcntl.flock(handle,fcntl.LOCK_EX)
        while subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            time.sleep(10)
        attempt=folder/f"attempt{len(list(folder.glob('attempt*')))+1:02d}"
        attempt.mkdir()
        measured={}
        for graph in ('off','on'):
            print('Fixed original FP16+DART75',graph,flush=True)
            measured[graph]=measure(attempt,graph)
        assert measured['on']==measured['off'], 'Fixed graph/eager mismatch in output tokens or retained positions'
        save(attempt/'result.json',dict(passed=True,matched_cells=4,graph=measured['on'],eager=measured['off']))
        print('PASSED all four fixed input cells',flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    main()
