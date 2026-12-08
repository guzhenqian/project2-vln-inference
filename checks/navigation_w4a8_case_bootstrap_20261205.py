"""Paired case-cluster bootstrap of pooled real navigation request latency."""
import numpy as np


def _ordered_requests(case_rows, case_ids):
    times = [np.asarray(case_rows[key], dtype=np.float64) for key in case_ids]
    for key, values in zip(case_ids, times):
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Expected positive finite real request times for case {key}")
    all_times = np.concatenate(times)
    owners = np.repeat(np.arange(len(times)), [len(values) for values in times])
    order = np.argsort(all_times)
    return all_times[order], owners[order]


def _weighted_quantiles(ordered, case_counts, probabilities):
    times, owners = ordered
    cumulative = np.cumsum(case_counts[owners])
    ranks = (cumulative[-1] - 1) * probabilities
    lower = np.floor(ranks).astype(int)
    upper = np.ceil(ranks).astype(int)
    left = times[np.searchsorted(cumulative, lower, side="right")]
    right = times[np.searchsorted(cumulative, upper, side="right")]
    return left + (ranks - lower) * (right - left)


def paired_latency_ci(baseline_by_case, candidate_by_case, *, draws=4000, seed=7):
    """Resample entire matched episodes and retain every request from both arms."""
    if not baseline_by_case or baseline_by_case.keys() != candidate_by_case.keys():
        raise ValueError("Both arms must cover the same nonempty set of case IDs")
    ids = sorted(baseline_by_case)
    n = len(ids)
    probabilities = np.array([0.50, 0.95])
    baseline = _ordered_requests(baseline_by_case, ids)
    candidate = _ordered_requests(candidate_by_case, ids)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((draws, len(probabilities)))
    for index in range(draws):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n)
        before = _weighted_quantiles(baseline, counts, probabilities)
        after = _weighted_quantiles(candidate, counts, probabilities)
        bootstrap[index] = 100 * (1 - after / before)
    before = np.quantile(baseline[0], probabilities)
    after = np.quantile(candidate[0], probabilities)
    intervals = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    result = dict(cases=n, draws=draws, seed=seed,
                  method="Paired case-cluster percentile bootstrap of pooled request quantiles; "
                         "conditional on this development roster and these runs.")
    for index, label in enumerate(("p50", "p95")):
        result[label] = dict(baseline_s=float(before[index]), candidate_s=float(after[index]),
                             reduction_pct=float(100 * (1 - after[index] / before[index])),
                             ci95_pct=intervals[:, index].tolist())
    return result
