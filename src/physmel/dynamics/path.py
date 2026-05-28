from __future__ import annotations

import torch

OSCILLATION_CV = 0.2


def trajectory_features(
    trajectory: torch.Tensor,
    times: torch.Tensor,
    carrying: torch.Tensor,
    t_thresh: float,
    t_max: float,
) -> torch.Tensor:
    tumor = trajectory[:, :, 0]
    immune = trajectory[:, :, 1]

    auc_tumor = torch.trapezoid(tumor, times, dim=1) / t_max
    auc_immune = torch.trapezoid(immune, times, dim=1) / t_max

    quarter = max(tumor.shape[1] // 4, 1)
    tail = tumor[:, -quarter:]
    tail_mean = tail.mean(dim=1)
    tail_std = tail.std(dim=1, unbiased=False)
    cv = tail_std / (tail_mean.abs() + 1e-6)

    final_tumor = tumor[:, -1]
    oscillatory = cv > OSCILLATION_CV
    escape = (~oscillatory) & (final_tumor > 0.5 * carrying)
    control = ~(oscillatory | escape)
    onehot = torch.stack([control.float(), escape.float(), oscillatory.float()], dim=1)

    crossed = tumor > t_thresh
    has_cross = crossed.any(dim=1)
    first_index = torch.argmax(crossed.to(torch.int64), dim=1)
    crossing_time = times[first_index]
    tau = torch.where(has_cross, crossing_time, torch.full_like(crossing_time, t_max)) / t_max

    return torch.cat(
        [
            auc_tumor.unsqueeze(1),
            auc_immune.unsqueeze(1),
            onehot,
            tau.unsqueeze(1),
            cv.unsqueeze(1),
        ],
        dim=1,
    )
