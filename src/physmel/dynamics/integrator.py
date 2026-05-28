from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from physmel.namelist.spec import ModelCfg


@runtime_checkable
class OdeField(Protocol):
    def __call__(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class TrajectorySolver(Protocol):
    def integrate(
        self, field: OdeField, state0: torch.Tensor, times: torch.Tensor
    ) -> torch.Tensor: ...


class DopriSolver:
    def __init__(self, rtol: float, atol: float) -> None:
        self.rtol = rtol
        self.atol = atol

    def integrate(self, field: OdeField, state0: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        from torchdiffeq import odeint

        solution = odeint(field, state0, times, method="dopri5", rtol=self.rtol, atol=self.atol)
        ordered: torch.Tensor = solution.permute(1, 0, 2).contiguous()
        return ordered


class FixedStepSolver:
    def __init__(self, substeps: int = 1) -> None:
        self.substeps = max(substeps, 1)

    def integrate(self, field: OdeField, state0: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        states = [state0]
        state = state0
        for index in range(times.shape[0] - 1):
            t0 = times[index]
            step = (times[index + 1] - t0) / self.substeps
            for sub in range(self.substeps):
                t = t0 + sub * step
                state = _rk4_step(field, t, state, step)
            states.append(state)
        return torch.stack(states, dim=1)


def _rk4_step(
    field: OdeField, t: torch.Tensor, state: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    k1 = field(t, state)
    k2 = field(t + step / 2, state + step / 2 * k1)
    k3 = field(t + step / 2, state + step / 2 * k2)
    k4 = field(t + step, state + step * k3)
    return state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def build_solver(cfg: ModelCfg) -> TrajectorySolver:
    if cfg.solver == "dopri5":
        return DopriSolver(cfg.rtol, cfg.atol)
    return FixedStepSolver(cfg.rk4_steps // max(cfg.n_eval_points - 1, 1) or 1)
