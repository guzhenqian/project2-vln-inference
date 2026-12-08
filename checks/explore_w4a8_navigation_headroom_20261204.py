"""CPU-only, causal replay of two speed opportunities on accepted W4A8 navigation traces."""
from collections import Counter, OrderedDict, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/navigation_w4a8_same100_20261201.json"
OUT = ROOT / "logs/navigation_w4a8_headroom_20261204"


def image_work(keys, cache, capacity):
    """Look up all images before inserting any misses; reset at episode boundaries."""
    existing = set(cache)
    new = set(keys) - existing
    for key in keys:
        cache[key] = None
        cache.move_to_end(key)
    while len(cache) > capacity:
        cache.popitem(last=False)
    return len(new)


def draft_replay(ids, history, lookahead=4):
    """Propose from earlier episode-local outputs. Compare only after freezing the proposal."""
    transitions = defaultdict(Counter)
    for seq in history:
        for i in range(1, len(seq)):
            for length in range(1, min(4, i) + 1):
                transitions[tuple(seq[i-length:i])][seq[i]] += 1
    position = 1  # Prefill has already produced the first visible token.
    rounds = accepted = proposed = 0
    while position < len(ids):
        prefix = list(ids[:position])
        guesses = []
        for _ in range(lookahead):
            distribution = None
            for length in range(min(4, len(prefix)), 0, -1):
                distribution = transitions.get(tuple(prefix[-length:]))
                if distribution:
                    break
            if not distribution:
                break
            guess = distribution.most_common(1)[0][0]
            guesses.append(guess)
            prefix.append(guess)
        # Count a matched draft prefix plus one sampled correction / bonus, limited by EOS.
        hits = 0
        for guess, actual in zip(guesses, ids[position:]):
            if guess != actual:
                break
            hits += 1
        accepted += hits
        proposed += len(guesses)
        position = min(len(ids), position + hits + 1)
        rounds += 1
    return rounds, proposed, accepted


def group_summary(group):
    model = ROOT / group["recipe"]["model"]
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    eos = json.loads((model / "generation_config.json").read_bytes())["eos_token_id"]
    requests = {(r["episode_id"], r["step"]): r for r in group["request_rows"]}
    totals = {c: Counter() for c in (96, 200)}
    simulated_http = {c: [] for c in totals}
    actual_http, per_request, cases = [], [], []
    spec = Counter()
    for case in group["cases"]:
        trajectory = (ROOT / case["steps_source"]).read_bytes()
        assert sha256(trajectory).hexdigest() == case["steps_sha256"]
        caches = {c: OrderedDict() for c in totals}
        history = deque(maxlen=16)
        case_start = len(actual_http)
        for line in trajectory.splitlines():
            step = json.loads(line)
            if not step["model_called"]:
                continue
            r = requests[(case["episode_id"], step["step"])]
            http = r["http_s"] * 1000
            actual_http.append(http)
            keys = step["request_image_sha256"]
            assert len(keys) == step["image_count"] > 0
            for capacity, cache in caches.items():
                misses = image_work(keys, cache, capacity)
                totals[capacity].update(requests=1, slots=len(keys), reused=len(keys)-misses, all_hits=int(not misses))
                # Linear-cost what-if, omits cache handling, CPU transfers, fixed encoder startup and numerical differences.
                simulated_http[capacity].append(http - r["vision_ms"] * (1 - misses/len(keys)))
            ids = tokenizer.encode(step["raw"], add_special_tokens=False).ids
            if len(ids) != r["completion_tokens"] or step["finish_reason"] != "stop":
                spec["excluded_retokenization_or_finish_mismatch"] += 1
                history.clear()
                continue
            seq = ids + [eos]  # Explicit proxy for natural termination after the returned text.
            rounds, proposed, accepted = draft_replay(seq, history)
            history.append(seq)
            spec.update(requests=1, visible=len(ids), serial_steps_with_eos=len(seq)-1,
                        verification_rounds=rounds, proposed=proposed, accepted=accepted)
            per_request.append(rounds)
        cases.append(len(actual_http)-case_start)
    assert len(cases) == 100 and len(actual_http) == group["actual_model_calls"] == len(requests)
    med = median(actual_http)
    return dict(cases=len(cases), requests=len(requests), mean_http_ms=fmean(actual_http), p50_http_ms=med,
                p50_target_ms=0.9*med, mean_target_saving_ms=0.1*fmean(actual_http),
                images={c:dict(t, slot_reuse_fraction=t["reused"]/t["slots"],
                               idealized_linear_cost_p50_ms=median(simulated_http[c]),
                               idealized_linear_cost_p50_reduction=1-median(simulated_http[c])/med)
                        for c,t in totals.items()},
                speculative_draft=dict(spec, average_serial_steps=spec["serial_steps_with_eos"]/spec["requests"],
                                       average_verification_rounds=fmean(per_request),
                                       verifier_round_count_reduction=1-spec["verification_rounds"]/spec["serial_steps_with_eos"]))


if __name__ == "__main__":
    raw = SOURCE.read_bytes()
    src = json.loads(raw)
    assert src["status"] == "complete"
    result = dict(source=SOURCE.relative_to(ROOT).as_posix(), sha256=sha256(raw).hexdigest(),
                  evidence="offline trace opportunities, not measured speedups",
                  image_assumptions="Per-episode LRU, SHA of request JPEG, deduplicates current slots, linear encoder-time model with zero overhead; no workload/policy change",
                  draft_assumptions="Previous 16 completed replies within the same episode only, longest matching 1..4-token suffix, draft up to four; first token from prefill, hypothetical final natural EOS. No GPU verifier, sampling equivalence, timing or quality verified.",
                  groups={k: group_summary(src["groups"][k]) for k in ("awq_candidate","gptq_candidate")})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"opportunities.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result["groups"], ensure_ascii=True))
