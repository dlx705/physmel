from __future__ import annotations

import torch

from physmel.dynamics.penalties import (
    bounded_activity_penalty,
    bounded_growth_penalty,
    physics_penalty,
    positivity_penalty,
)


def test_positivity_zero_when_feasible() -> None:
    feasible = torch.rand(4, 8, 2) + 0.1
    assert positivity_penalty(feasible).item() == 0.0


def test_positivity_positive_and_gradient_pushes_up() -> None:
    trajectory = torch.full((2, 5, 2), -0.5, requires_grad=True)
    penalty = positivity_penalty(trajectory)
    assert penalty.item() > 0.0
    penalty.backward()
    assert torch.all(trajectory.grad < 0)


def test_bounded_growth_activates_above_capacity() -> None:
    tumor = torch.tensor([[0.2, 0.5, 1.4]])
    carrying = torch.tensor([1.0])
    assert bounded_growth_penalty(tumor, carrying).item() > 0.0
    assert bounded_growth_penalty(torch.tensor([[0.2, 0.5, 0.9]]), carrying).item() == 0.0


def test_bounded_activity_penalises_both_tails() -> None:
    below = bounded_activity_penalty(torch.tensor([[-0.3, 0.0]]), 0.0, 2.0)
    above = bounded_activity_penalty(torch.tensor([[2.5, 3.0]]), 0.0, 2.0)
    inside = bounded_activity_penalty(torch.tensor([[0.5, 1.5]]), 0.0, 2.0)
    assert below.item() > 0.0
    assert above.item() > 0.0
    assert inside.item() == 0.0


def test_physics_penalty_combines_terms() -> None:
    trajectory = torch.zeros(3, 6, 2)
    trajectory[:, :, 0] = -0.2
    carrying = torch.full((3,), 1.0)
    total = physics_penalty(trajectory, carrying, 0.0, 2.0, 1.0, 1.0, 1.0)
    assert total.item() > 0.0
