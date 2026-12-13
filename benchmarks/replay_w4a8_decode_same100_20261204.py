"""Replay frozen natural requests with real returned Token IDs; no actions/SR/SPL."""
import argparse
import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
import urllib.request

from replay_w4a8_same_payload_20261204 import ROOT, BASE, make_payload, save


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_uris(bundle, entries):
    uris = {}
    for key in {key for entry in entries for key in entry['images']}:
        binary = (bundle/'images'/(key+'.jpg')).read_bytes()
        assert sha256(binary).hexdigest() == key
        uris[key] = 'data:image/jpeg;base64,'+base64.b64encode(binary).decode('ascii')
    return uris


def request_one(entry, uris, model, port, opener):
    payload = make_payload(entry, uris, model)
    # Observability only: sampling, EOS and full input remain unchanged.
    payload['return_token_ids'] = True
    started = utc()
    begin = time.perf_counter()
    wire = json.dumps(payload).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
        data=wire, headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=120) as handle:
        response = json.load(handle)
    elapsed = time.perf_counter()-begin
    ended = utc()
    assert response['model'] == model and len(response['choices']) == 1
    assert response['usage']['prompt_tokens'] == entry['prompt_tokens']
    choice = response['choices'][0]
    tokens = choice['message'].get('gen_tokens')
    assert isinstance(tokens, list) and len(tokens) == response['usage']['completion_tokens'] > 0
    assert all(isinstance(token, int) for token in tokens)
    raw = choice['message']['content']
    return dict(episode_id=entry['episode_id'], trajectory_id=entry.get('trajectory_id'),
        step=entry['step'], http_s=elapsed, input_sha256=sha256(wire).hexdigest(),
        started_utc=started, ended_utc=ended, output=raw, output_token_ids=tokens,
        output_token_ids_sha256=sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),
        usage=response['usage'], finish_reason=choice['finish_reason'], response=response,
        reference_text_equal=raw == entry['reference_output'],
        reference_completion_count_equal=len(tokens) == entry['reference_completion_tokens'])


def replay(bundle, service, port, out):
    assert BASE in bundle.parents and BASE in service.parents and BASE in out.parents and not out.exists()
    launch = json.loads((service/'launch.json').read_bytes())
    manifest = json.loads((bundle/'manifest.json').read_bytes())
    assert launch['model_weights_sha256'] == manifest['source_model_weights_sha256']
    assert len(manifest['entries']) == len(set(entry['episode_id'] for entry in manifest['entries'])) == 100
    uris = load_uris(bundle, manifest['entries'])
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    out.mkdir(parents=True)
    saved = []
    with (out/'requests.jsonl').open('x',encoding='utf-8') as stream:
        for entry in manifest['entries']:
            row = request_one(entry, uris, launch['model_name'], port, opener)
            saved.append(row)
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
    save(out/'result.json',dict(status='complete',requests=len(saved),
        bundle_sha256=sha256((bundle/'manifest.json').read_bytes()).hexdigest(),
        ordered_input_sha256=[row['input_sha256'] for row in saved],
        timing='JSON encode + HTTP round trip + body parse; request preparation/base64 and audit excluded',
        generation=dict(temperature=.3,top_p=.95,max_tokens=512,seed=7,natural_eos=True),
        token_observation='return_token_ids=True; actual API message.gen_tokens, never retokenized text',
        scope='One frozen real request per development case; no actions fed back and no SR/SPL measured.'))
    print(json.dumps(dict(status='complete',requests=len(saved))),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path);parser.add_argument('service',type=Path)
    parser.add_argument('port',type=int);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    replay(args.bundle.resolve(),args.service.resolve(),args.port,args.output.resolve())
