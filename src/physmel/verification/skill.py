from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _as_float(values: NDArray[np.float64] | list[float]) -> FloatArray:
    return np.asarray(values, dtype=np.float64)


def concordance_index(risk: FloatArray, time: FloatArray, event: FloatArray) -> float:
    risk = _as_float(risk)
    time = _as_float(time)
    event = _as_float(event)
    comparable = (time[:, None] < time[None, :]) & (event[:, None] > 0.5)
    denom = float(comparable.sum())
    if denom == 0.0:
        return 0.5
    higher = (risk[:, None] > risk[None, :]).astype(np.float64)
    tied = (risk[:, None] == risk[None, :]).astype(np.float64)
    concordant = float(((higher + 0.5 * tied) * comparable).sum())
    return concordant / denom


def time_dependent_auc(
    risk: FloatArray, time: FloatArray, event: FloatArray, horizon: float
) -> float:
    risk = _as_float(risk)
    time = _as_float(time)
    event = _as_float(event)
    cases = (time <= horizon) & (event > 0.5)
    controls = time > horizon
    if not cases.any() or not controls.any():
        return float("nan")
    case_risk = risk[cases][:, None]
    control_risk = risk[controls][None, :]
    greater = (case_risk > control_risk).astype(np.float64)
    tied = (case_risk == control_risk).astype(np.float64)
    return float((greater + 0.5 * tied).mean())


def _km_censoring(time: FloatArray, event: FloatArray) -> tuple[FloatArray, FloatArray]:
    order = np.argsort(time, kind="stable")
    t_sorted = time[order]
    censor = (event[order] < 0.5).astype(np.float64)
    n = time.shape[0]
    at_risk = n - np.arange(n)
    factors = np.where(at_risk > 0, 1.0 - censor / at_risk, 1.0)
    surv = np.cumprod(factors)
    return t_sorted, surv


def _censoring_at(t_sorted: FloatArray, surv: FloatArray, query: float) -> float:
    idx = int(np.searchsorted(t_sorted, query, side="right")) - 1
    if idx < 0:
        return 1.0
    return float(surv[idx])


def breslow_baseline_survival(
    risk: FloatArray, time: FloatArray, event: FloatArray, horizons: FloatArray
) -> FloatArray:
    risk = _as_float(risk)
    time = _as_float(time)
    event = _as_float(event)
    horizons = _as_float(horizons)
    exp_risk = np.exp(risk - risk.max())
    order = np.argsort(time, kind="stable")
    t_sorted = time[order]
    e_sorted = event[order]
    risk_set_sum = np.cumsum(exp_risk[order][::-1])[::-1]
    increments = np.where(e_sorted > 0.5, 1.0 / np.maximum(risk_set_sum, 1e-12), 0.0)
    cumulative = np.cumsum(increments)
    baseline_at = np.array(
        [cumulative[max(int(np.searchsorted(t_sorted, h, side="right")) - 1, 0)] for h in horizons],
        dtype=np.float64,
    )
    baseline_at = np.where(horizons < t_sorted[0], 0.0, baseline_at)
    survival = np.exp(-np.outer(exp_risk, baseline_at))
    return survival.astype(np.float64)


def integrated_brier_score(
    risk: FloatArray, time: FloatArray, event: FloatArray, horizons: FloatArray
) -> float:
    risk = _as_float(risk)
    time = _as_float(time)
    event = _as_float(event)
    horizons = _as_float(horizons)
    survival = breslow_baseline_survival(risk, time, event, horizons)
    t_sorted, censor_surv = _km_censoring(time, event)
    scores = np.zeros(horizons.shape[0], dtype=np.float64)
    for h_idx, horizon in enumerate(horizons):
        surv = survival[:, h_idx]
        died = (time <= horizon) & (event > 0.5)
        alive = time > horizon
        weight_event = np.array(
            [_censoring_at(t_sorted, censor_surv, t) for t in time], dtype=np.float64
        )
        weight_horizon = _censoring_at(t_sorted, censor_surv, float(horizon))
        contribution = np.zeros(time.shape[0], dtype=np.float64)
        contribution[died] = (surv[died] ** 2) / np.maximum(weight_event[died], 1e-12)
        contribution[alive] = ((1.0 - surv[alive]) ** 2) / max(weight_horizon, 1e-12)
        scores[h_idx] = float(contribution.mean())
    if horizons.shape[0] == 1:
        return float(scores[0])
    return float(np.trapezoid(scores, horizons) / (horizons[-1] - horizons[0]))
