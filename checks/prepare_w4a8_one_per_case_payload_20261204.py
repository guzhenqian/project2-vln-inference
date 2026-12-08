"""Freeze one outcome-independent real request per historical development case.

CPU preparation only: no model, runtime, torch, simulation or HTTP imports.
The JPEG conversion exactly follows replay_w4a8_same_payload_20261204.py.
This is 100 fixed requests per algorithm, not 100 complete navigation episodes.
"""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'logs/navigation_w4a8_vision_reuse_20261204'
REPORT = ROOT / 'reports/navigation_w4a8_same100_20261201.json'
ROSTER = ROOT / 'data/baseline/navigation_quant_20261201/same100.json'
JPEG_RULE = ROOT / 'checks/replay_w4a8_same_payload_20261204.py'
SELECTION_PREFIX = 'w4a8-confirm-v1|'
ALGORITHMS = ('awq', 'gptq')


def digest(binary):
    return sha256(binary).hexdigest()


def save(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def local(source):
    path = (ROOT / source).resolve()
    assert path == ROOT or ROOT in path.parents, source
    return path


def relative(path):
    return path.relative_to(ROOT).as_posix()


def configure_cpu():
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '1'
    affinity = None
    if hasattr(os, 'sched_getaffinity'):
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {available[-1]})
        affinity = sorted(os.sched_getaffinity(0))
    if hasattr(os, 'nice'):
        current = os.getpriority(os.PRIO_PROCESS, 0)
        if current < 19:
            os.nice(19 - current)
    return dict(single_thread_environment=True, cpu_affinity=affinity,
                process_nice=os.getpriority(os.PRIO_PROCESS, 0)
                if hasattr(os, 'getpriority') else None,
                gpu_imports_or_actions=False)


def load_plan(algorithm):
    report_bytes = REPORT.read_bytes()
    report = json.loads(report_bytes)
    roster_bytes = ROSTER.read_bytes()
    roster = json.loads(roster_bytes)
    assert report['status'] == 'complete'
    group = report['groups'][algorithm + '_candidate']
    ids = [str(value) for value in roster['episodes']]
    tids = [str(value) for value in roster['trajectory_ids']]
    assert len(ids) == len(set(ids)) == len(tids) == 100
    assert group['case_count'] == 100 and not group['missing_case_ids']
    assert [str(c['episode_id']) for c in group['cases']] == ids
    assert [str(c['trajectory_id']) for c in group['cases']] == tids
    assert (roster['temperature'], roster['top_p'], roster['max_tokens'],
            roster['seed']) == (.3, .95, 512, 7)
    batches = {batch['source']: batch for batch in group['batches']}
    for batch in batches.values():
        raw = local(batch['source']).read_bytes()
        assert digest(raw) == batch['source_sha256'], batch['source']
        assert json.loads(raw)['model_weights_sha256'] == group['model_weights_sha256']
    selected = []
    for case in group['cases']:
        # Selection uses only the case identity and actual call count.
        # Success, duration, text, token count and candidate outputs are unused.
        source = local(case['steps_source'])
        raw = source.read_bytes()
        assert digest(raw) == case['steps_sha256'], str(source)
        steps = [json.loads(line) for line in raw.splitlines()]
        calls = [s for s in steps if s['model_called']]
        assert len(calls) == case['actual_model_calls'] and calls
        eid = str(case['episode_id'])
        selection_digest = digest((SELECTION_PREFIX + eid).encode('utf-8'))
        index = int(selection_digest, 16) % len(calls)
        chosen = calls[index]
        assert str(chosen['episode_id']) == eid
        # A selected error would fail the preparation; it is never replaced.
        assert chosen.get('error') is None, (eid, 'selected request has an error')
        assert len(chosen['request_text']) == 3
        assert len(chosen['request_image_sha256']) == chosen['image_count']
        history = deque(maxlen=200)
        found = False
        for step in steps:
            frame = (source.parent.parent / step['frame']).resolve()
            assert source.parent in frame.parents, str(frame)
            history.append(frame)
            if step is chosen:
                found = True
                break
        assert found
        prior = list(history)[:-1]
        if len(prior) > 8:
            prior = [prior[round(i * (len(prior) - 1) / 7)] for i in range(8)]
        current = history[-1]
        frames = (prior or [current]) + [current]
        assert len(frames) == chosen['image_count']
        assert all(frame.is_file() for frame in frames)
        batch = batches[case['batch_source']]
        entry = dict(episode_id=eid, trajectory_id=str(case['trajectory_id']),
                     step=chosen['step'], images=chosen['request_image_sha256'],
                     texts=chosen['request_text'],
                     prompt_tokens=chosen['usage']['prompt_tokens'],
                     reference_output=chosen['raw'],
                     reference_completion_tokens=chosen['usage']['completion_tokens'],
                     selected_model_call_index=index, model_call_count=len(calls),
                     selection_digest=selection_digest,
                     source_steps=relative(source), source_steps_sha256=digest(raw),
                     source_batch=case['batch_source'],
                     source_batch_result_sha256=batch['source_sha256'],
                     source_frames=[relative(frame) for frame in frames])
        selected.append(entry)
    return dict(schema_version=1, algorithm=algorithm,
                source=relative(REPORT), source_result_sha256=digest(report_bytes),
                roster_source=relative(ROSTER), roster_sha256=digest(roster_bytes),
                selection='int(sha256(UTF8("w4a8-confirm-v1|" + episode_id)).hexdigest(), 16) % model_call_count; zero-based index into all model_called steps; fixed original100 case order',
                selection_excludes_outcomes=True, per_case_limit=1,
                episodes=ids, trajectory_ids=tids,
                source_model_weights_sha256=group['model_weights_sha256'],
                recipe=group['recipe'], effective_common_engine=group['effective_common_engine'],
                generation=dict(temperature=.3, top_p=.95, max_tokens=512, seed=7),
                jpeg_rule_source=relative(JPEG_RULE),
                jpeg_rule_source_sha256=digest(JPEG_RULE.read_bytes()),
                preparer_source=relative(Path(__file__).resolve()),
                preparer_source_sha256=digest(Path(__file__).read_bytes()),
                reference_generated_token_ids_available=False,
                scope='100 equally weighted historical development episodes, exactly one real request each; fixed-input replay only, not 100 complete navigation runs; no SR/SPL inference',
                entries=selected)


def prepare(algorithm, cpu, yield_ms):
    from PIL import Image, __version__ as pillow_version
    plan = load_plan(algorithm)
    bundle = BASE / ('bundle_' + algorithm + '_one_per_case_v1')
    bundle.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle / 'manifest.json'
    plan_path = bundle / 'selection_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_bytes()) == plan, 'Frozen plan differs; use a new version'
    else:
        assert not manifest_path.exists()
        save(plan_path, plan)
    if manifest_path.exists():
        frozen = json.loads(manifest_path.read_bytes())
        assert all(frozen[key] == value for key, value in plan.items())
        for ident in {key for entry in frozen['entries'] for key in entry['images']}:
            assert digest((bundle / 'images' / (ident + '.jpg')).read_bytes()) == ident
        print(json.dumps(dict(algorithm=algorithm, status='already_frozen',
                              manifest_sha256=digest(manifest_path.read_bytes()))), flush=True)
        return
    images = bundle / 'images'
    images.mkdir(exist_ok=True)
    evidence = {}
    for order, entry in enumerate(plan['entries']):
        for source, expected in zip(entry['source_frames'], entry['images']):
            if source not in evidence:
                raw = local(source).read_bytes()
                with Image.open(BytesIO(raw)) as frame:
                    with BytesIO() as buffer:
                        frame.convert('RGB').save(buffer, format='JPEG')
                        binary = buffer.getvalue()
                actual = digest(binary)
                assert actual == expected, (source, actual, expected)
                output = images / (actual + '.jpg')
                if output.exists():
                    assert digest(output.read_bytes()) == actual
                else:
                    temporary = output.with_suffix('.jpg.tmp')
                    temporary.write_bytes(binary)
                    temporary.replace(output)
                assert digest(output.read_bytes()) == expected
                evidence[source] = dict(source_png_sha256=digest(raw),
                                        actual_jpeg_sha256=actual,
                                        expected_request_jpeg_sha256=expected)
                if yield_ms:
                    time.sleep(yield_ms / 1000.0)
            assert evidence[source]['actual_jpeg_sha256'] == expected
        if (order + 1) % 10 == 0:
            save(bundle / 'preparation_progress.json',
                 dict(status='preparing', algorithm=algorithm, cases_verified=order + 1,
                      requests_target=100, source_frames_verified=len(evidence)))
            print(json.dumps(dict(algorithm=algorithm, cases_verified=order + 1,
                                  source_frames_verified=len(evidence))), flush=True)
    keys = {key for entry in plan['entries'] for key in entry['images']}
    assert len(plan['entries']) == 100
    assert [entry['episode_id'] for entry in plan['entries']] == plan['episodes']
    for ident in keys:
        assert digest((images / (ident + '.jpg')).read_bytes()) == ident
    evidence_path = bundle / 'image_source_evidence.json'
    save(evidence_path, evidence)
    frozen = dict(plan, frozen_utc=datetime.now(timezone.utc).isoformat(),
                  status='complete', actual_jpeg_sha256_all_match=True,
                  images_unique=len(keys), source_frame_paths=len(evidence),
                  image_slots=sum(len(entry['images']) for entry in plan['entries']),
                  image_count_distribution=dict(sorted(Counter(len(entry['images']) for entry in plan['entries']).items())),
                  completion_token_distribution=dict(sorted(Counter(entry['reference_completion_tokens'] for entry in plan['entries']).items())),
                  image_source_evidence=relative(evidence_path),
                  image_source_evidence_sha256=digest(evidence_path.read_bytes()),
                  preparation=dict(cpu, python=platform.python_version(),
                                   executable=sys.executable, pillow=pillow_version,
                                   yield_ms_per_new_frame=yield_ms))
    save(manifest_path, frozen)
    save(bundle / 'frozen.json', dict(status='frozen', manifest_sha256=digest(manifest_path.read_bytes()),
                                    selection_plan_sha256=digest(plan_path.read_bytes()),
                                    unique_episodes=100, requests=100,
                                    actual_jpeg_sha256_all_match=True))
    save(bundle / 'preparation_progress.json', dict(status='complete', algorithm=algorithm,
                                                  cases_verified=100, requests_target=100,
                                                  source_frames_verified=len(evidence)))
    print(json.dumps(dict(algorithm=algorithm, status='frozen', requests=100,
                          images=len(keys), manifest=relative(manifest_path),
                          manifest_sha256=digest(manifest_path.read_bytes()))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--algorithms', nargs='+', choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument('--yield-ms', type=int, default=20)
    args = parser.parse_args()
    assert len(args.algorithms) == len(set(args.algorithms)) and 0 <= args.yield_ms <= 1000
    if not args.execute:
        print(json.dumps(dict(status='prepared_script_only', gpu_started=False,
                              execute_required=True, algorithms=args.algorithms,
                              preparer_source_sha256=digest(Path(__file__).read_bytes()))))
        return
    cpu = configure_cpu()
    for algorithm in args.algorithms:
        prepare(algorithm, cpu, args.yield_ms)


if __name__ == '__main__':
    main()
