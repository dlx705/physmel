from __future__ import annotations

import torch


def positivity_penalty(trajectory: torch.Tensor) -> torch.Tensor:
    negative = torch.relu(-trajectory)
    return negative.pow(2).sum(dim=(1, 2)).mean()


def bounded_growth_penalty(tumor: torch.Tensor, carrying: torch.Tensor) -> torch.Tensor:
    overflow = torch.relu(tumor - carrying.unsqueeze(1))
    return overflow.pow(2).sum(dim=1).mean()


def bounded_activity_penalty(total: torch.Tensor, c_min: float, c_max: float) -> torch.Tensor:
    below = torch.relu(c_min - total)
    above = torch.relu(total - c_max)
    return (below.pow(2) + above.pow(2)).sum(dim=1).mean()


def physics_penalty(
    trajectory: torch.Tensor,
    carrying: torch.Tensor,
    c_min: float,
    c_max: float,
    w_positivity: float,
    w_bounded_growth: float,
    w_bounded_activity: float,
) -> torch.Tensor:
    tumor = trajectory[:, :, 0]
    immune = trajectory[:, :, 1]
    total = tumor + immune
    return (
        w_positivity * positivity_penalty(trajectory)
        + w_bounded_growth * bounded_growth_penalty(tumor, carrying)
        + w_bounded_activity * bounded_activity_penalty(total, c_min, c_max)
    )
