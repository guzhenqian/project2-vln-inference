"""Replay consecutive histories with a cold cache at each case and actual token-ID observation."""
import argparse
import json
from pathlib import Path
import urllib.request

from replay_w4a8_decode_same100_20261204 import load_uris, request_one, save, ROOT

BASE = ROOT / 'logs/navigation_w4a8_next_20261204'


def replay(bundle, service, port, out):
    assert all(BASE in path.parents for path in (bundle,service,out))
    manifest = json.loads((bundle/'manifest.json').read_bytes())
    launch = json.loads((service/'launch.json').read_bytes())
    assert launch['model_weights_sha256'] == manifest['source_model_weights_sha256']
    entries = manifest['entries']
    assert manifest['per_case_limit'] == 12 and len(manifest['episodes']) == 12
    uris = load_uris(bundle,entries)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    out.mkdir(parents=True,exist_ok=False)
    epochs = []
    with (out/'requests.jsonl').open('x',encoding='utf-8') as f:
        for entry in entries:
            eid = entry['episode_id']
            if not epochs or eid != epochs[-1]:
                assert eid not in epochs
                save(service/'vision_cache_epoch.json',dict(epoch='replay_case_'+eid,reason='new case starts cold'))
                epochs.append(eid)
            row = request_one(entry,uris,launch['model_name'],port,opener)
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            f.flush()
    assert epochs == manifest['episodes']
    save(out/'result.json',dict(requests=len(entries),cases=epochs,status='complete',token_observation='message.gen_tokens'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('service',type=Path)
    p.add_argument('port',type=int)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    replay(a.bundle.resolve(),a.service.resolve(),a.port,a.out.resolve())
