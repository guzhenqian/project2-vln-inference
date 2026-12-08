"""Freeze twelve additional case histories for causal, case-cold real HTTP replay."""
import argparse
from collections import Counter, deque
from io import BytesIO
import json
from pathlib import Path
import time

from prepare_w4a8_one_per_case_payload_20261204 import configure_cpu, digest, local, relative, save, REPORT, ROSTER, ROOT


BASE = ROOT / 'logs/navigation_w4a8_next_20261204'
PILOT = ROOT / 'logs/navigation_w4a8_decode_20261204/navigation4_groupmajor_v1/manifest.json'
RULE = ('First twelve cases in original100 after excluding the four pilot cases. '
        'First up to twelve consecutive genuine model calls from each new case; every case starts with an empty cache.')


def freeze(algorithm, write_images):
    roster_bytes, report_bytes, pilot_bytes = (p.read_bytes() for p in (ROSTER,REPORT,PILOT))
    roster, report, pilot = (json.loads(v) for v in (roster_bytes,report_bytes,pilot_bytes))
    excluded = set(map(str,pilot['episodes']))
    assert len(excluded) == 4
    group = report['groups'][algorithm+'_candidate']
    case_ids = [str(s) for s in roster['episodes'] if str(s) not in excluded][:12]
    cases = {str(c['episode_id']):c for c in group['cases']}
    out = BASE/('bundle_'+algorithm+'_holdout12_history12_v1')
    entries, step_hashes, counts = [], {}, []
    for eid in case_ids:
        case = cases[eid]
        path = local(case['steps_source'])
        raw = path.read_bytes()
        assert digest(raw) == case['steps_sha256']
        step_hashes[eid] = dict(path=case['steps_source'],sha256=case['steps_sha256'])
        history = deque(maxlen=200)
        total = 0
        for line in raw.splitlines():
            step = json.loads(line)
            frame = path.parent.parent / step['frame']
            assert path.parent in frame.parents
            history.append(frame)
            if not step['model_called']:
                continue
            assert step['error'] is None
            prior = list(history)[:-1]
            if len(prior) > 8:
                prior = [prior[round(i*(len(prior)-1)/7)] for i in range(8)]
            images = (prior or [frame]) + [frame]
            assert len(images) == step['image_count'] == len(step['request_image_sha256'])
            entries.append(dict(episode_id=eid,trajectory_id=str(case['trajectory_id']),step=step['step'],
                                images=step['request_image_sha256'], texts=step['request_text'],
                                reference_output=step['raw'],prompt_tokens=step['usage']['prompt_tokens'],
                                reference_completion_tokens=step['usage']['completion_tokens'],
                                source_frames=[relative(v) for v in images]))
            total += 1
            if total == 12:
                break
        assert total == min(12,case['actual_model_calls'])
        counts.append(total)
    plan = dict(selection=RULE, per_case_limit=12, episodes=case_ids,excluded_pilot_cases=sorted(excluded),
                groupsize=counts, entries=entries, source=relative(REPORT), source_result_sha256=digest(report_bytes),
                original100_source=relative(ROSTER),original100_sha256=digest(roster_bytes),
                pilot_source=relative(PILOT),pilot_sha256=digest(pilot_bytes),steps_sources=step_hashes,
                source_model_weights_sha256=group['model_weights_sha256'],
                prep_source_sha256=digest(Path(__file__).read_bytes()),generation=dict(temperature=.3,top_p=.95,max_tokens=512,seed=7))
    if not write_images:
        print(algorithm,case_ids,counts)
        return
    from PIL import Image
    out.mkdir(parents=True,exist_ok=True)
    images = out/'images'
    images.mkdir(exist_ok=True)
    plan_file = out/'selection_plan.json'
    if plan_file.exists():
        assert json.loads(plan_file.read_bytes()) == plan, 'A frozen selection already exists with different inputs'
    else:
        save(plan_file,plan)
    evidence = {}
    for entry in entries:
        for name,expected in zip(entry['source_frames'],entry['images']):
            if name in evidence:
                assert evidence[name]['jpeg_sha256'] == expected
                continue
            raw = local(name).read_bytes()
            with Image.open(BytesIO(raw)) as img, BytesIO() as buffer:
                img.convert('RGB').save(buffer,format='JPEG')
                binary = buffer.getvalue()
            assert digest(binary) == expected
            dest = images/(expected+'.jpg')
            if not dest.exists():
                tmp = dest.with_suffix('.tmp')
                tmp.write_bytes(binary)
                tmp.replace(dest)
            assert digest(dest.read_bytes()) == expected
            evidence[name] = dict(png_sha256=digest(raw), jpeg_sha256=expected)
            time.sleep(.012)
    save(out/'image_evidence.json',evidence)
    final = dict(plan, status='complete', actual_jpeg_sha256_all_match=True,
                 unique_jpegs=len({key for ent in entries for key in ent['images']}),
                 image_count_distribution=dict(Counter(len(ent['images']) for ent in entries)),
                 evidence_sha256=digest((out/'image_evidence.json').read_bytes()))
    manifest = out/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == json.loads(json.dumps(final))
    else:
        save(manifest,final)
    print(algorithm, len(entries), len(evidence), digest(manifest.read_bytes()),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args = p.parse_args()
    if args.execute:
        configure_cpu()
    for method in ('awq','gptq'):
        freeze(method,args.execute)
