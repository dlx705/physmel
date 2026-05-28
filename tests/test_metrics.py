from __future__ import annotations

import math

import numpy as np

from physmel.verification.skill import (
    breslow_baseline_survival,
    concordance_index,
    integrated_brier_score,
    time_dependent_auc,
)


def test_concordance_perfect_and_inverted() -> None:
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1.0, 1.0, 1.0])
    assert concordance_index(np.array([3.0, 2.0, 1.0]), time, event) == 1.0
    assert concordance_index(np.array([1.0, 2.0, 3.0]), time, event) == 0.0


def test_concordance_handles_ties() -> None:
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1.0, 1.0, 1.0])
    value = concordance_index(np.array([2.0, 2.0, 1.0]), time, event)
    assert math.isclose(value, 2.5 / 3.0, rel_tol=1e-9)


def test_time_dependent_auc_separates_cases() -> None:
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, 1.0, 0.0, 0.0])
    auc = time_dependent_auc(np.array([5.0, 4.0, 1.0, 0.0]), time, event, horizon=2.5)
    assert auc == 1.0


def test_breslow_survival_is_monotone_and_bounded() -> None:
    rng = np.random.default_rng(0)
    n = 40
    risk = rng.normal(size=n)
    time = rng.uniform(1.0, 100.0, size=n)
    event = (rng.random(n) > 0.4).astype(float)
    horizons = np.array([20.0, 50.0, 90.0])
    survival = breslow_baseline_survival(risk, time, event, horizons)
    assert survival.shape == (n, 3)
    assert np.all(survival > 0.0) and np.all(survival <= 1.0 + 1e-9)
    assert np.all(np.diff(survival, axis=1) <= 1e-9)


def test_integrated_brier_finite_and_reasonable() -> None:
    rng = np.random.default_rng(1)
    n = 60
    risk = rng.normal(size=n)
    time = rng.uniform(1.0, 100.0, size=n)
    event = (rng.random(n) > 0.5).astype(float)
    score = integrated_brier_score(risk, time, event, np.array([20.0, 50.0, 80.0]))
    assert math.isfinite(score)
    assert 0.0 <= score <= 1.0
