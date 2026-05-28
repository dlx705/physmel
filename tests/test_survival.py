from __future__ import annotations

import math

import torch

from physmel.dynamics.hazard import cox_partial_likelihood, risk_to_hazard_ratio


def test_partial_likelihood_matches_hand_calculation() -> None:
    risk = torch.tensor([1.0, 0.0, 2.0])
    time = torch.tensor([1.0, 2.0, 3.0])
    event = torch.tensor([1.0, 1.0, 1.0])
    expected = (
        -(
            (2.0 - 2.0)
            + (0.0 - math.log(math.e**2 + 1.0))
            + (1.0 - math.log(math.e**2 + 1.0 + math.e))
        )
        / 3.0
    )
    value = cox_partial_likelihood(risk, time, event)
    assert math.isclose(value.item(), expected, rel_tol=1e-5)


def test_loss_invariant_to_global_shift() -> None:
    risk = torch.tensor([0.4, -1.1, 2.2, 0.0])
    time = torch.tensor([5.0, 1.0, 8.0, 3.0])
    event = torch.tensor([1.0, 1.0, 0.0, 1.0])
    base = cox_partial_likelihood(risk, time, event)
    shifted = cox_partial_likelihood(risk + 3.7, time, event)
    assert math.isclose(base.item(), shifted.item(), rel_tol=1e-5)


def test_concordant_ranking_beats_discordant() -> None:
    time = torch.tensor([1.0, 2.0, 3.0, 4.0])
    event = torch.tensor([1.0, 1.0, 1.0, 1.0])
    concordant = cox_partial_likelihood(torch.tensor([3.0, 2.0, 1.0, 0.0]), time, event)
    discordant = cox_partial_likelihood(torch.tensor([0.0, 1.0, 2.0, 3.0]), time, event)
    assert concordant.item() < discordant.item()


def test_hazard_ratio() -> None:
    ratio = risk_to_hazard_ratio(torch.tensor([1.0]), torch.tensor([0.0]))
    assert math.isclose(ratio.item(), math.e, rel_tol=1e-5)
