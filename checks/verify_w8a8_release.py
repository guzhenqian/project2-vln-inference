"""Recompute the four W8A8 navigation results from public per-request samples."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PROTOCOL = ROOT / "setup/reproduction/navigation_20261208/w8a8/protocol.json"


def read_json(path, expected_hash=None):
    data = path.read_bytes()
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{path.name}: SHA256 mismatch")
    return json.loads(data)


def extract_windows(arm, batches):
    """Project the private result onto the public fields, in frozen roster order."""
    windows = []
    for window, ids in zip(arm["windows"], batches, strict=True):
        rows = []
        for eid in ids:
            case = arm["cases"][eid]
            if case["batch"] != window["result"]["path"] or case["episode_id"] != eid:
                raise ValueError(f"Source window mismatch for episode {eid}")
            rows.append(dict(episode_id=eid, trajectory_id=case["trajectory_id"],
                             success=case["success"], spl=case["spl"],
                             http_s=[req["http_s"] for req in case["requests"]]))
        windows.append(dict(peak_mib=int(window["memory"]["peak_mib"]), cases=rows))
    return windows


def compute(windows):
    cases = [case for window in windows for case in window["cases"]]
    times = [t for case in cases for t in case["http_s"]]
    successes = sum(case["success"] for case in cases)
    # Inclusive interpolation uses rank (n - 1) * p on pooled request times.
    quantiles = statistics.quantiles(times, n=100, method="inclusive")
    return dict(cases=len(cases), successes=successes, sr_pct=100 * successes / len(cases),
                spl=statistics.fmean(case["spl"] for case in cases),
                valid_requests=len(times), single_step_mean_ms=1000 * statistics.fmean(times),
                single_step_p50_s=quantiles[49], single_step_p95_s=quantiles[94],
                peak_mib=max(window["peak_mib"] for window in windows))


def verify_windows(windows, batches, tracks):
    for window, batch in zip(windows, batches, strict=True):
        if not isinstance(window["peak_mib"], int) or window["peak_mib"] <= 0:
            raise ValueError("Expected a positive peak in MiB")
        for case, eid in zip(window["cases"], batch, strict=True):
            if case["episode_id"] != eid or case["trajectory_id"] != tracks[eid]:
                raise ValueError(f"Case or trajectory mismatch at {eid}")
            if case["success"] not in (0, 1) or not 0 <= case["spl"] <= case["success"]:
                raise ValueError(f"Invalid navigation score for episode {eid}")
            if not case["http_s"] or not all(math.isfinite(t) and t > 0 for t in case["http_s"]):
                raise ValueError(f"Invalid latency for episode {eid}")


def main():
    published = read_json(REPORTS / "project_progress_20261208.json")
    study = published["experiments"]["w8a8"]
    samples = read_json(REPORTS / "w8a8_latency_samples_20261212.json")
    detail = study["detailed_result"]
    if samples["source_sha256"] != detail["sha256"]:
        raise ValueError("Detailed result fingerprint differs from the published summary")
    protocol = read_json(PROTOCOL, samples["protocol_sha256"])
    roster = published["roster"]
    data = read_json(ROOT / roster["path"], roster["sha256"])
    tracks = dict(zip(data["episodes"], data["trajectory_ids"], strict=True))
    batches = [protocol["four"], *protocol["windows"]]
    ids = [eid for batch in batches for eid in batch]
    if (len(tracks) != 100 or len(ids) != 100 or set(ids) != tracks.keys()
            or [len(batch) for batch in batches] != [4] + [16] * 6):
        raise ValueError("The 4 + 96 cases must cover the fixed roster exactly once")
    # A public checkout only needs the extract. A local archive can verify every field.
    path = ROOT / detail["path"]
    raw = read_json(path, detail["sha256"]) if path.is_file() else None
    precision = {"spl": 4, "single_step_mean_ms": 2, "single_step_p50_s": 6, "single_step_p95_s": 6}
    print("method version cases successes requests SPL P50_s P95_s mean_ms peak_MiB")
    for method in ("awq", "gptq"):
        reference = study["groups"][method]
        results = {}
        extra = {}
        paired = {}
        for version, arm in (("before", "baseline"), ("after", "combined")):
            windows = samples["groups"][method][version]
            verify_windows(windows, batches, tracks)
            if raw and windows != extract_windows(raw["study"][method]["arms"][arm], batches):
                raise ValueError(f"{method}/{version}: public samples differ from source")
            full = compute(windows)
            results[version] = full
            extra[version] = compute(windows[1:])
            paired[version] = [case for window in windows for case in window["cases"]]
            for key, value in full.items():
                if round(value, precision.get(key, 0)) != reference[version][key]:
                    raise ValueError(f"{method}/{version}: {key} differs from summary")
            for row in (full, extra[version]):
                print(f"{method} {version} {row['cases']} {row['successes']} {row['valid_requests']} "
                      f"{row['spl']:.4f} {row['single_step_p50_s']:.6f} {row['single_step_p95_s']:.6f} "
                      f"{row['single_step_mean_ms']:.2f} {row['peak_mib']}")
        faster = 0
        for base, opt in zip(paired["before"], paired["after"], strict=True):
            if (base["success"] != opt["success"] or base["spl"] != opt["spl"]
                    or len(base["http_s"]) != len(opt["http_s"])):
                raise ValueError(f"{method}: scores or request counts differ at episode {base['episode_id']}")
            faster += statistics.median(opt["http_s"]) < statistics.median(base["http_s"])
        print(f"{method} cases with lower median latency: {faster}/100")
        for name, key in (("p50", "single_step_p50_s"), ("p95", "single_step_p95_s"),
                          ("mean", "single_step_mean_ms")):
            change = 100 * (1 - results["after"][key] / results["before"][key])
            if round(change, 2) != reference["latency_reduction_pct"][name]:
                raise ValueError(f"{method}: {name} reduction differs from summary")
            remaining = 100 * (1 - extra["after"][key] / extra["before"][key])
            print(f"{method} {name} reduction: {change:.2f}% (100 cases), {remaining:.2f}% (96 cases)")
    print("PASS: four published 100-case results and latency reductions verified.")
    if raw:
        print("PASS: local detailed result SHA256 and all extracted samples verified.")


if __name__ == "__main__":
    main()
