from __future__ import annotations

import math
from pathlib import Path

import torch

from physmel.archive.entropy import set_seed
from physmel.archive.sink import FileSink
from physmel.feeds.records import Batch
from physmel.forecast.assemble import assemble_model
from physmel.namelist.spec import ExperimentCfg


def test_seed_makes_initialisation_reproducible(
    experiment: ExperimentCfg, one_batch: Batch
) -> None:
    set_seed(0)
    first = assemble_model(experiment)
    first.set_threshold(0.5)
    set_seed(0)
    second = assemble_model(experiment)
    second.set_threshold(0.5)
    with torch.no_grad():
        risk_a = first(one_batch).risk
        risk_b = second(one_batch).risk
    assert torch.allclose(risk_a, risk_b)


def test_checkpoint_roundtrip_restores_state(
    experiment: ExperimentCfg, one_batch: Batch, tmp_path: Path
) -> None:
    set_seed(0)
    model = assemble_model(experiment)
    model.set_threshold(0.77)
    with torch.no_grad():
        baseline = model(one_batch).risk

    sink = FileSink(tmp_path)
    sink.save_checkpoint(
        {"model_state": model.state_dict(), "seed": 0, "threshold": 0.77},
        tmp_path / "run.ckpt",
    )
    state = sink.load_checkpoint(tmp_path / "run.ckpt")
    assert state["seed"] == 0
    assert state["threshold"] == 0.77

    set_seed(999)
    restored = assemble_model(experiment)
    restored.load_state_dict(state["model_state"])
    with torch.no_grad():
        recovered = restored(one_batch).risk
    assert torch.allclose(baseline, recovered)
    assert math.isclose(float(restored.get_buffer("t_thresh").item()), 0.77, abs_tol=1e-6)
