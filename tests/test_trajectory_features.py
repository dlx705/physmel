from __future__ import annotations

import math

import torch

from physmel.dynamics.path import trajectory_features


def _times(n: int, t_max: float) -> torch.Tensor:
    return torch.linspace(0.0, t_max, n)


def test_feature_vector_is_seven_dimensional() -> None:
    n, t_max = 11, 10.0
    traj = torch.full((3, n, 2), 0.1)
    feats = trajectory_features(traj, _times(n, t_max), torch.full((3,), 2.0), 0.5, t_max)
    assert feats.shape == (3, 7)


def test_regimes_control_escape_oscillatory() -> None:
    n, t_max = 11, 10.0
    times = _times(n, t_max)
    control = torch.full((n, 2), 0.1)
    escape = torch.stack([torch.linspace(0.1, 1.5, n), torch.full((n,), 0.1)], dim=1)
    osc = torch.full((n, 2), 0.3)
    osc[-2, 0] = 0.2
    osc[-1, 0] = 1.8
    traj = torch.stack([control, escape, osc], dim=0)
    feats = trajectory_features(traj, times, torch.full((3,), 2.0), 0.5, t_max)
    onehot = feats[:, 2:5]
    assert torch.equal(onehot[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.equal(onehot[1], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(onehot[2], torch.tensor([0.0, 0.0, 1.0]))


def test_auc_matches_trapezoid_of_constant() -> None:
    n, t_max = 11, 10.0
    traj = torch.full((1, n, 2), 0.4)
    feats = trajectory_features(traj, _times(n, t_max), torch.full((1,), 2.0), 5.0, t_max)
    assert math.isclose(feats[0, 0].item(), 0.4, rel_tol=1e-5)
    assert math.isclose(feats[0, 5].item(), 1.0, rel_tol=1e-5)


def test_tau_critical_is_first_crossing() -> None:
    n, t_max = 11, 10.0
    tumor = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    traj = torch.stack([tumor, torch.full((n,), 0.1)], dim=1).unsqueeze(0)
    feats = trajectory_features(traj, _times(n, t_max), torch.full((1,), 2.0), 0.5, t_max)
    assert math.isclose(feats[0, 5].item(), 0.6, rel_tol=1e-5)
