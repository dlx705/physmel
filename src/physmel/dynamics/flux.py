from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class DynamicsField(Protocol):
    def derivative(self, state: torch.Tensor, params: torch.Tensor) -> torch.Tensor: ...

    def regularized_parameters(self) -> list[nn.Parameter]: ...


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, out_dim),
    )


class NeuralResidual(nn.Module):
    def __init__(self, latent_dim: int, hidden: int) -> None:
        super().__init__()
        self.net_tumor = _mlp(latent_dim, hidden, 1)
        self.net_immune = _mlp(latent_dim, hidden, 1)
        for net in (self.net_tumor, self.net_immune):
            final = net[-1]
            assert isinstance(final, nn.Linear)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.net_tumor(state), self.net_immune(state)], dim=1)


class LotkaVolterraField(nn.Module):
    def __init__(self, latent_dim: int, residual_hidden: int, use_residual: bool) -> None:
        super().__init__()
        if latent_dim < 3:
            raise ValueError("latent_dim must exceed the two interpretable dimensions")
        self.latent_dim = latent_dim
        self.use_residual = use_residual
        self.residual = NeuralResidual(latent_dim, residual_hidden) if use_residual else None
        self.recurrent = nn.GRUCell(2, latent_dim - 2)
        self.latent_proj = nn.Linear(latent_dim - 2, latent_dim - 2)
        nn.init.zeros_(self.latent_proj.weight)
        nn.init.zeros_(self.latent_proj.bias)

    def derivative(self, state: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        tumor = state[:, 0]
        immune = state[:, 1]
        r, carrying, kill, alpha, beta, delta, gamma = params.unbind(dim=1)
        growth = r * tumor * (1.0 - tumor / carrying)
        predation = kill * tumor * immune
        if self.residual is not None:
            residual = self.residual(state)
            res_tumor = residual[:, 0]
            res_immune = residual[:, 1]
        else:
            res_tumor = torch.zeros_like(tumor)
            res_immune = torch.zeros_like(immune)
        d_tumor = growth - predation + res_tumor
        d_immune = (
            alpha + beta * tumor * immune - delta * immune - gamma * tumor * immune + res_immune
        )
        rest = state[:, 2:]
        gated = self.recurrent(state[:, :2], rest)
        rest_dot = self.latent_proj(gated - rest)
        return torch.cat([d_tumor.unsqueeze(1), d_immune.unsqueeze(1), rest_dot], dim=1)

    def regularized_parameters(self) -> list[nn.Parameter]:
        if self.residual is None:
            return []
        return list(self.residual.parameters())


class FreeNeuralField(nn.Module):
    def __init__(self, latent_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = _mlp(latent_dim, hidden, latent_dim)
        final = self.net[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def derivative(self, state: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        flow: torch.Tensor = self.net(state)
        return flow

    def regularized_parameters(self) -> list[nn.Parameter]:
        return []
