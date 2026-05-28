from __future__ import annotations

import math
from pathlib import Path

from physmel.archive.sink import FileSink
from physmel.forecast.train import train_experiment
from physmel.namelist.reader import load_experiment

REPO = Path(__file__).resolve().parents[1]


def test_two_step_training_run_is_finite(tmp_path: Path) -> None:
    cfg = load_experiment(REPO / "configs" / "experiment" / "_smoke.json", use_env=False)
    seed = cfg.train.seeds[0]
    sink = FileSink(tmp_path / cfg.name)
    result = train_experiment(cfg, sink, seed)

    assert result["steps"] == 2
    assert math.isfinite(result["final_loss"])
    assert 0.0 <= result["val_cindex_os"] <= 1.0
    assert (tmp_path / cfg.name / f"seed_{seed}.ckpt").exists()
    assert (tmp_path / cfg.name / "train.jsonl").exists()
