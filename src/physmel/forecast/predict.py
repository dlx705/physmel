from __future__ import annotations

from typing import Any

import numpy as np
import torch

from physmel.dynamics.model import WorldModel
from physmel.dynamics.rates import ODE_PARAMETER_NAMES
from physmel.feeds.intake import batches_from_cohort
from physmel.feeds.records import EncodedCohort

_REGIMES = ("immune_control", "immune_escape", "oscillatory")


def predict_patient(
    model: WorldModel, encoded: EncodedCohort, index: int, device: torch.device
) -> dict[str, Any]:
    model.eval()
    indices = np.array([index], dtype=np.int64)
    batch = next(
        batches_from_cohort(
            encoded, indices, batch_size=1, target="os", device=device, shuffle=False, seed=0
        )
    )
    with torch.no_grad():
        output = model(batch)
    params = output.ode_params[0].detach().cpu().numpy().astype(np.float64)
    features = output.traj_features[0].detach().cpu().numpy().astype(np.float64)
    regime_index = int(np.argmax(features[2:5]))
    trajectory = output.trajectory[0].detach().cpu().numpy().astype(np.float64)
    return {
        "patient_id": encoded.patient_ids[index],
        "risk": float(output.risk[0].item()),
        "regime": _REGIMES[regime_index],
        "ode_parameters": dict(zip(ODE_PARAMETER_NAMES, params.tolist(), strict=True)),
        "auc_tumor": float(features[0]),
        "auc_immune": float(features[1]),
        "tau_critical": float(features[5]),
        "tumor_trajectory": trajectory[:, 0].tolist(),
        "immune_trajectory": trajectory[:, 1].tolist(),
        "times": output.times.detach().cpu().numpy().astype(np.float64).tolist(),
    }
