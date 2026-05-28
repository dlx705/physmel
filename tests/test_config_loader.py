from __future__ import annotations

import json
from pathlib import Path

from physmel.namelist.reader import load_experiment, resolve_overrides

REPO = Path(__file__).resolve().parents[1]


def test_main_config_matches_paper_compute_profile() -> None:
    cfg = load_experiment(REPO / "configs" / "experiment" / "main.json", use_env=False)
    assert cfg.train.batch_size == 32
    assert cfg.train.epochs == 200
    assert cfg.train.warmup_epochs == 10
    assert cfg.train.lr == 1e-4
    assert cfg.train.weight_decay == 1e-5
    assert cfg.train.lambda_phys == 0.1
    assert cfg.train.lambda_reg == 0.01
    assert cfg.train.seeds == (42, 123, 456, 789, 1024)
    assert cfg.model.latent_dim == 128
    assert cfg.model.t_max == 365.0
    assert cfg.model.n_eval_points == 100


def test_extends_chain_merges_parent(tmp_path: Path) -> None:
    base = {"name": "base", "train": {"lr": 1e-4, "epochs": 200}}
    child = {"extends": "base.json", "name": "child", "train": {"lr": 5e-4}}
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    (tmp_path / "child.json").write_text(json.dumps(child), encoding="utf-8")
    cfg = load_experiment(tmp_path / "child.json", use_env=False)
    assert cfg.name == "child"
    assert cfg.train.lr == 5e-4
    assert cfg.train.epochs == 200


def test_cli_overrides_take_precedence(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exp.json"
    cfg_file.write_text(json.dumps({"name": "x", "train": {"lr": 1e-4}}), encoding="utf-8")
    overrides = resolve_overrides(
        ["train.lr=2e-3", "model.dynamics=neural_ode", "train.seeds=1,2,3"]
    )
    cfg = load_experiment(cfg_file, overrides=overrides, use_env=False)
    assert cfg.train.lr == 2e-3
    assert cfg.model.dynamics == "neural_ode"
    assert cfg.train.seeds == (1, 2, 3)


def test_env_overrides_below_cli(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg_file = tmp_path / "exp.json"
    cfg_file.write_text(json.dumps({"name": "x", "train": {"lr": 1e-4}}), encoding="utf-8")
    monkeypatch.setenv("PHYSMEL_TRAIN__LR", "9e-4")
    env_cfg = load_experiment(cfg_file, use_env=True)
    assert env_cfg.train.lr == 9e-4
    cli_cfg = load_experiment(cfg_file, overrides={"train": {"lr": 1e-3}}, use_env=True)
    assert cli_cfg.train.lr == 1e-3
