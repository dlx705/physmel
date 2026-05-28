from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from physmel.dynamics.model import WorldModel
from physmel.feeds.intake import batches_from_cohort
from physmel.feeds.records import EncodedCohort
from physmel.namelist.spec import ExperimentCfg
from physmel.verification.significance import bootstrap_ci, logrank_test
from physmel.verification.skill import concordance_index, integrated_brier_score, time_dependent_auc


def collect_predictions(
    model: WorldModel,
    encoded: EncodedCohort,
    indices: NDArray[np.int64],
    device: torch.device,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    model.eval()
    risks: list[NDArray[np.float64]] = []
    features: list[NDArray[np.float64]] = []
    with torch.no_grad():
        for batch in batches_from_cohort(
            encoded, indices, batch_size=128, target="os", device=device, shuffle=False, seed=0
        ):
            output = model(batch)
            risks.append(output.risk.detach().cpu().numpy().astype(np.float64))
            features.append(output.traj_features.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(risks), np.concatenate(features)


def evaluate_split(
    model: WorldModel,
    encoded: EncodedCohort,
    indices: NDArray[np.int64],
    cfg: ExperimentCfg,
    device: torch.device,
) -> dict[str, Any]:
    risk, features = collect_predictions(model, encoded, indices, device)
    t_os = encoded.t_os[indices].astype(np.float64)
    e_os = encoded.e_os[indices].astype(np.float64)
    t_mfs = encoded.t_mfs[indices].astype(np.float64)
    e_mfs = encoded.e_mfs[indices].astype(np.float64)
    horizons = np.asarray(cfg.eval.horizons_days, dtype=np.float64)

    c_os, lo, hi = bootstrap_ci(
        concordance_index,
        risk,
        t_os,
        e_os,
        n_resamples=cfg.eval.n_bootstrap,
        seed=cfg.eval.bootstrap_seed,
    )
    regime = np.argmax(features[:, 2:5], axis=1)
    control = regime == 0
    escape = regime == 1
    mask = control | escape
    if mask.sum() > 1 and escape.any() and control.any():
        _, logrank_p = logrank_test(t_os[mask], e_os[mask], escape[mask].astype(np.float64))
    else:
        logrank_p = float("nan")

    return {
        "cohort": (
            encoded.patient_ids[indices[0]].split("-")[0] if indices.size else cfg.data.cohort
        ),
        "n": int(indices.size),
        "cindex_os": c_os,
        "cindex_os_ci": [lo, hi],
        "cindex_mfs": concordance_index(risk, t_mfs, e_mfs),
        "auc_by_horizon": [time_dependent_auc(risk, t_os, e_os, float(h)) for h in horizons],
        "integrated_brier": integrated_brier_score(risk, t_os, e_os, horizons),
        "regime_fractions": {
            "immune_control": float(control.mean()),
            "immune_escape": float(escape.mean()),
            "oscillatory": float((regime == 2).mean()),
        },
        "logrank_escape_vs_control_p": logrank_p,
    }
