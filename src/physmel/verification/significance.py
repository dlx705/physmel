from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
MetricFn = Callable[[FloatArray, FloatArray, FloatArray], float]


def bootstrap_ci(
    metric: MetricFn,
    risk: FloatArray,
    time: FloatArray,
    event: FloatArray,
    *,
    n_resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = risk.shape[0]
    point = metric(risk, time, event)
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = metric(risk[idx], time[idx], event[idx])
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return point, lo, hi


def paired_permutation_test(
    scores_a: FloatArray, scores_b: FloatArray, *, n_permutations: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    observed = float(diff.mean())
    n = diff.shape[0]
    count = 0
    for _ in range(n_permutations):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        if abs(float((signs * diff).mean())) >= abs(observed):
            count += 1
    p_value = (count + 1) / (n_permutations + 1)
    return observed, p_value


def holm_bonferroni(
    p_values: FloatArray, alpha: float = 0.05
) -> tuple[NDArray[np.bool_], FloatArray]:
    p_values = np.asarray(p_values, dtype=np.float64)
    m = p_values.shape[0]
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p_values[idx]
        running = max(running, value)
        adjusted[idx] = min(running, 1.0)
    reject = adjusted < alpha
    return reject, adjusted


def logrank_test(time: FloatArray, event: FloatArray, group: FloatArray) -> tuple[float, float]:
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=np.float64)
    group = np.asarray(group, dtype=np.float64)
    event_times = np.unique(time[event > 0.5])
    observed_minus_expected = 0.0
    variance = 0.0
    for t in event_times:
        at_risk = time >= t
        n_total = float(at_risk.sum())
        n_group = float((at_risk & (group > 0.5)).sum())
        deaths = (time == t) & (event > 0.5)
        d_total = float(deaths.sum())
        d_group = float((deaths & (group > 0.5)).sum())
        if n_total <= 1.0:
            continue
        expected = d_total * n_group / n_total
        var = (
            d_total
            * (n_group / n_total)
            * (1.0 - n_group / n_total)
            * (n_total - d_total)
            / (n_total - 1.0)
        )
        observed_minus_expected += d_group - expected
        variance += var
    if variance <= 0.0:
        return 0.0, 1.0
    chi_sq = observed_minus_expected**2 / variance
    p_value = math.erfc(math.sqrt(chi_sq / 2.0))
    return chi_sq, p_value


def spearman_correlation(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[0]
    rank_x = np.argsort(np.argsort(x)).astype(np.float64)
    rank_y = np.argsort(np.argsort(y)).astype(np.float64)
    rank_x -= rank_x.mean()
    rank_y -= rank_y.mean()
    denom = math.sqrt(float((rank_x**2).sum()) * float((rank_y**2).sum()))
    if denom == 0.0:
        return 0.0, 1.0
    rho = float((rank_x * rank_y).sum() / denom)
    if n <= 3 or abs(rho) >= 1.0:
        return rho, 0.0 if abs(rho) >= 1.0 else 1.0
    z = math.atanh(rho) * math.sqrt(n - 3)
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return rho, p_value


def cohen_kappa(labels_a: FloatArray, labels_b: FloatArray) -> float:
    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)
    categories = np.unique(np.concatenate([labels_a, labels_b]))
    observed = float((labels_a == labels_b).mean())
    expected = 0.0
    for category in categories:
        p_a = float((labels_a == category).mean())
        p_b = float((labels_b == category).mean())
        expected += p_a * p_b
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)
