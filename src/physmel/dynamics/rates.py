from __future__ import annotations

import torch
from torch import nn

ODE_PARAMETER_NAMES: tuple[str, ...] = ("r", "K", "k", "alpha", "beta", "delta", "gamma")


class OdeParameterHead(nn.Module):
    def __init__(self, latent_dim: int, k_floor: float = 1e-2) -> None:
        super().__init__()
        self.k_floor = k_floor
        self.project = nn.Linear(latent_dim, len(ODE_PARAMETER_NAMES))
        nn.init.normal_(self.project.weight, std=0.01)
        with torch.no_grad():
            bias = torch.full((len(ODE_PARAMETER_NAMES),), -2.97)
            bias[1] = 0.541
            self.project.bias.copy_(bias)

    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        params = nn.functional.softplus(self.project(z0))
        carrying = params[:, 1:2].clamp_min(self.k_floor)
        return torch.cat([params[:, :1], carrying, params[:, 2:]], dim=1)
