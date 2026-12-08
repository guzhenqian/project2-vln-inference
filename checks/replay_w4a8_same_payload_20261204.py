"""Prepare exact historical navigation requests (Habitat Python) or replay on an owned service.

The launcher owns model startup, two shape warmups, numerical gates and shutdown.
The client sends only the frozen ordered requests and never acts on their outputs.
"""
import argparse
import base64
from collections import deque
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'logs/navigation_w4a8_vision_reuse_20261204'
SYSTEM = 'You are a visual language navigation model.'


def save(path, value):
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def prepare(arm, bundle, limit):
    from PIL import Image
    result = json.loads((arm/'result.json').read_bytes())
    roster = json.loads((arm/'case_manifest.json').read_bytes())
    assert (roster['temperature'],roster['top_p'],roster['max_tokens'],roster['seed']) == (.3,.95,512,7)
    assert limit>0 and not bundle.exists() and BASE in bundle.parents and BASE in arm.parents
    bundle.mkdir(parents=True)
    images = bundle/'images'
    images.mkdir()
    known_paths = {}
    entries = []
    for eid in roster['episodes']:
        history = deque(maxlen=200)
        case = arm/'navigation'/('episode_'+str(eid))
        calls = 0
        for line in (case/'steps.jsonl').read_bytes().splitlines():
            step = json.loads(line)
            current = arm/'navigation'/step['frame']
            history.append(current)
            if not step['model_called']:
                continue
            prior = list(history)[:-1]
            if len(prior) > 8:
                prior = [prior[round(i*(len(prior)-1)/7)] for i in range(8)]
            selected = (prior or [current])+[current]
            assert len(selected)==step['image_count']==len(step['request_image_sha256'])
            for frame, expected in zip(selected,step['request_image_sha256']):
                if frame not in known_paths:
                    with Image.open(str(frame)) as source:
                        with BytesIO() as stream:
                            source.convert('RGB').save(stream,format='JPEG')
                            binary=stream.getvalue()
                    ident=sha256(binary).hexdigest()
                    assert ident==expected, (str(frame), ident, expected)
                    known_paths[frame]=ident
                    output=images/(ident+'.jpg')
                    if not output.exists():
                        output.write_bytes(binary)
                assert known_paths[frame]==expected
            assert len(step['request_text'])==3 and step['error'] is None
            entries.append(dict(episode_id=str(eid),step=step['step'],images=step['request_image_sha256'],
                                texts=step['request_text'],prompt_tokens=step['usage']['prompt_tokens'],
                                reference_output=step['raw'],reference_completion_tokens=step['usage']['completion_tokens']))
            calls+=1
            if calls==limit:
                break
    save(bundle/'manifest.json',dict(source=str(arm.relative_to(ROOT)),source_result_sha256=sha256((arm/'result.json').read_bytes()).hexdigest(),
         selection='First consecutive real model calls per prespecified episode, capped before observing candidate outputs',
         per_case_limit=limit, episodes=roster['episodes'],source_model_weights_sha256=result['model_weights_sha256'],entries=entries))
    print('Prepared',len(entries),'requests',len(known_paths),'source frame paths')


def make_payload(entry,uris,model):
    a,b,c=entry['texts']
    def text(value):
        return {'type':'text','text':value}
    def image(key):
        return {'type':'image_url','image_url':{'url':uris[key]}}
    content=[text(a)]+[image(x) for x in entry['images'][:-1]]+[text(b),image(entry['images'][-1]),text(c)]
    messages=[{'role':'system','content':[text(SYSTEM)]},{'role':'user','content':content}]
    return dict(messages=messages,model=model,temperature=.3,top_p=.95,max_tokens=512,stream=False,seed=7)


def replay(bundle,service,port,out):
    assert BASE in service.parents and BASE in out.parents and not out.exists()
    launch=json.loads((service/'launch.json').read_bytes())
    manifest=json.loads((bundle/'manifest.json').read_bytes())
    assert launch['model_weights_sha256']==manifest['source_model_weights_sha256']
    for i in (0,1):
        if launch.get('vision_cache_contract',{}).get('mode')=='cpu':
            assert json.loads((service/('vision_cache_numeric_%04d.json'%i)).read_bytes())['passed']
    model=launch['model_name']
    uris={}
    for k in {key for e in manifest['entries'] for key in e['images']}:
        binary=(bundle/'images'/(k+'.jpg')).read_bytes()
        assert sha256(binary).hexdigest()==k
        uris[k]='data:image/jpeg;base64,'+base64.b64encode(binary).decode('ascii')
    out.mkdir(parents=True)
    previous=None
    saved=[]
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (out/'requests.jsonl').open('x',encoding='utf-8') as stream:
        for entry in manifest['entries']:
            eid=entry['episode_id']
            if eid!=previous:
                save(service/'vision_cache_epoch.json',dict(epoch='replay_case_'+eid,reason='fixed history starts cold'))
                previous=eid
            payload=make_payload(entry,uris,model)
            start=time.perf_counter()
            wire=json.dumps(payload).encode()
            request=urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions'%port,data=wire,
                                          headers={'Content-Type':'application/json'})
            with opener.open(request,timeout=120) as handle:
                response=json.load(handle)
            elapsed=time.perf_counter()-start
            choice=response['choices'][0]
            assert response['model']==model and response['usage']['prompt_tokens']==entry['prompt_tokens']
            raw=choice['message']['content']
            row=dict(episode_id=eid,step=entry['step'],http_s=elapsed,input_sha256=sha256(wire).hexdigest(),
                     output=raw,usage=response['usage'],finish_reason=choice['finish_reason'],
                     reference_text_equal=raw==entry['reference_output'])
            saved.append(row)
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush()
    save(out/'result.json',dict(status='complete',requests=len(saved),reference_text_equal=sum(r['reference_text_equal'] for r in saved),
         bundle_sha256=sha256((bundle/'manifest.json').read_bytes()).hexdigest(),timing='JSON encode, HTTP, body parse, same as navigation',
         scope='Frozen identical image/text histories, natural generation; outputs are not fed back and SR/SPL are not measured.'))
    print('Replayed',len(saved),'requests')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command')
    p=sub.add_parser('prepare')
    p.add_argument('arm',type=Path)
    p.add_argument('bundle',type=Path)
    p.add_argument('--limit',type=int,default=32)
    p=sub.add_parser('replay')
    p.add_argument('bundle',type=Path)
    p.add_argument('service',type=Path)
    p.add_argument('port',type=int)
    p.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.command=='prepare':
        prepare(args.arm.resolve(),args.bundle.resolve(),args.limit)
    elif args.command=='replay':
        replay(args.bundle.resolve(),args.service.resolve(),args.port,args.output.resolve())
    else:
        parser.error('choose prepare or replay')
