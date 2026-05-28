from __future__ import annotations

import math

import numpy as np

from physmel.verification.significance import (
    bootstrap_ci,
    cohen_kappa,
    holm_bonferroni,
    logrank_test,
    paired_permutation_test,
    spearman_correlation,
)
from physmel.verification.skill import concordance_index


def test_bootstrap_ci_brackets_point_estimate() -> None:
    rng = np.random.default_rng(0)
    n = 80
    time = rng.uniform(1.0, 100.0, size=n)
    risk = -time + rng.normal(scale=5.0, size=n)
    event = np.ones(n)
    point, lo, hi = bootstrap_ci(concordance_index, risk, time, event, n_resamples=200, seed=3)
    assert lo <= point <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_paired_permutation_symmetry() -> None:
    a = np.array([0.74, 0.71, 0.76, 0.73, 0.72, 0.75, 0.70, 0.77, 0.73, 0.74])
    b = np.array([0.66, 0.64, 0.68, 0.65, 0.67, 0.63, 0.62, 0.69, 0.66, 0.65])
    diff_ab, p_ab = paired_permutation_test(a, b, n_permutations=4000, seed=1)
    diff_ba, p_ba = paired_permutation_test(b, a, n_permutations=4000, seed=1)
    assert math.isclose(diff_ab, -diff_ba, rel_tol=1e-9)
    assert math.isclose(p_ab, p_ba, abs_tol=0.02)
    assert p_ab < 0.05


def test_holm_bonferroni_monotone_and_bounded() -> None:
    reject, adjusted = holm_bonferroni(np.array([0.001, 0.04, 0.2, 0.5]))
    assert np.all(adjusted >= np.array([0.001, 0.04, 0.2, 0.5]) - 1e-12)
    assert np.all(adjusted <= 1.0)
    assert bool(reject[0])


def test_logrank_separates_groups() -> None:
    time = np.concatenate([np.linspace(1, 20, 20), np.linspace(40, 90, 20)])
    event = np.ones(40)
    group = np.concatenate([np.ones(20), np.zeros(20)])
    chi_sq, p_value = logrank_test(time, event, group)
    assert chi_sq > 0.0
    assert p_value < 0.05


def test_spearman_recovers_monotone_relation() -> None:
    x = np.arange(30, dtype=float)
    rho, p_value = spearman_correlation(x, 2.0 * x + 1.0)
    assert math.isclose(rho, 1.0, rel_tol=1e-9)
    neg, _ = spearman_correlation(x, -x)
    assert math.isclose(neg, -1.0, rel_tol=1e-9)
    assert p_value <= 1.0


def test_cohen_kappa_perfect_and_chance() -> None:
    labels = np.array([0, 1, 2, 0, 1, 2])
    assert math.isclose(cohen_kappa(labels, labels.copy()), 1.0, rel_tol=1e-9)
    flipped = np.array([2, 0, 1, 2, 0, 1])
    assert cohen_kappa(labels, flipped) < 0.5
