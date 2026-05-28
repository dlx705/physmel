from __future__ import annotations

import torch

from physmel.dynamics.hazard import cox_partial_likelihood
from physmel.dynamics.penalties import physics_penalty
from physmel.feeds.records import Batch
from physmel.verification.skill import concordance_index


def _concordance(model, batch: Batch) -> float:  # type: ignore[no-untyped-def]
    with torch.no_grad():
        risk = model(batch).risk.cpu().numpy().astype(float)
    return concordance_index(
        risk, batch.time.cpu().numpy().astype(float), batch.event.cpu().numpy().astype(float)
    )


def test_single_batch_overfit_drives_loss_down(model, one_batch: Batch) -> None:  # type: ignore[no-untyped-def]
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    start_c = _concordance(model, one_batch)
    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        output = model(one_batch)
        loss = cox_partial_likelihood(
            output.risk, one_batch.time, one_batch.event
        ) + 0.1 * physics_penalty(
            output.trajectory, output.ode_params[:, 1], 0.0, 2.0, 1.0, 1.0, 1.0
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    assert all(t == t for t in losses)
    assert losses[-1] < losses[0]
    assert _concordance(model, one_batch) >= start_c + 0.1
