from __future__ import annotations

import torch


def cox_partial_likelihood(
    risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor
) -> torch.Tensor:
    order = torch.argsort(time, descending=True, stable=True)
    risk_sorted = risk[order]
    event_sorted = event[order]
    log_risk_set = torch.logcumsumexp(risk_sorted, dim=0)
    contributions = (risk_sorted - log_risk_set) * event_sorted
    n_events = event_sorted.sum().clamp_min(1.0)
    return -contributions.sum() / n_events


def risk_to_hazard_ratio(risk: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.exp(risk - reference)
