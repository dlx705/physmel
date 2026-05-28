from __future__ import annotations

import torch

from physmel.dynamics.hazard import cox_partial_likelihood
from physmel.feeds.records import Batch


def _grad_norm(tensor: torch.Tensor | None) -> float:
    assert tensor is not None
    return float(tensor.abs().sum().item())


def test_gradients_reach_all_trainable_blocks(model, one_batch: Batch) -> None:  # type: ignore[no-untyped-def]
    output = model(one_batch)
    loss = cox_partial_likelihood(output.risk, one_batch.time, one_batch.event)
    loss.backward()

    assert _grad_norm(model.param_head.project.weight.grad) > 0.0
    assert _grad_norm(model.fusion.path_proj.weight.grad) > 0.0
    assert _grad_norm(model.fusion.gen_proj.weight.grad) > 0.0
    assert _grad_norm(model.attention.score_value.weight.grad) > 0.0
    assert _grad_norm(model.cox_head[0].weight.grad) > 0.0

    residual_final = model.field.residual.net_tumor[-1]
    assert _grad_norm(residual_final.weight.grad) > 0.0


def test_trajectory_carries_gradient_to_dynamics(model, one_batch: Batch) -> None:  # type: ignore[no-untyped-def]
    output = model(one_batch)
    flow = output.trajectory.pow(2).mean()
    flow.backward()
    assert _grad_norm(model.param_head.project.weight.grad) > 0.0
