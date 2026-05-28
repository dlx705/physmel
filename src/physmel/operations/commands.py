from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from physmel.archive.journal import get_logger
from physmel.archive.sink import FileSink
from physmel.dynamics.model import WorldModel
from physmel.forecast.assemble import assemble_model, prepare_cohort, split_indices
from physmel.forecast.predict import predict_patient
from physmel.forecast.score import evaluate_split
from physmel.forecast.train import train_experiment
from physmel.namelist.reader import load_experiment, resolve_overrides
from physmel.namelist.spec import ExperimentCfg

_LOG = get_logger("operations")
Handler = Callable[[dict[str, str], list[str]], int]


def _load(flags: dict[str, str], overrides: list[str]) -> ExperimentCfg:
    return load_experiment(flags.get("config"), overrides=resolve_overrides(overrides))


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _restore(cfg: ExperimentCfg, ckpt_path: Path) -> tuple[WorldModel, dict[str, Any]]:
    sink = FileSink(ckpt_path.parent)
    state = sink.load_checkpoint(ckpt_path)
    model = assemble_model(cfg)
    model.load_state_dict(state["model_state"])
    model.set_threshold(float(state["threshold"]))
    return model, state


def cmd_fit(flags: dict[str, str], overrides: list[str]) -> int:
    cfg = _load(flags, overrides)
    sink = FileSink(Path(flags.get("out", cfg.output_dir)) / cfg.name)
    seeds = [int(flags["seed"])] if "seed" in flags else list(cfg.train.seeds)
    results = [train_experiment(cfg, sink, seed) for seed in seeds]
    for result in results:
        sink.record("summary", result)
    _emit({"experiment": cfg.name, "runs": results})
    return 0


def cmd_evaluate(flags: dict[str, str], overrides: list[str]) -> int:
    cfg = _load(flags, overrides)
    if "ckpt" not in flags:
        _LOG.error("evaluate requires --ckpt")
        return 2
    model, state = _restore(cfg, Path(flags["ckpt"]))
    encoded = prepare_cohort(cfg, int(state["seed"]))
    _, val_idx = split_indices(len(encoded), cfg.data.val_fraction, int(state["seed"]))
    device = torch.device("cpu")
    _emit(evaluate_split(model, encoded, val_idx, cfg, device))
    return 0


def cmd_infer(flags: dict[str, str], overrides: list[str]) -> int:
    cfg = _load(flags, overrides)
    if "ckpt" not in flags:
        _LOG.error("infer requires --ckpt")
        return 2
    model, state = _restore(cfg, Path(flags["ckpt"]))
    encoded = prepare_cohort(cfg, int(state["seed"]))
    result = predict_patient(model, encoded, int(flags.get("patient", "0")), torch.device("cpu"))
    summary = {
        k: v
        for k, v in result.items()
        if k not in {"tumor_trajectory", "immune_trajectory", "times"}
    }
    _emit(summary)
    return 0


def cmd_export_trace(flags: dict[str, str], overrides: list[str]) -> int:
    cfg = _load(flags, overrides)
    if "ckpt" not in flags:
        _LOG.error("export-trace requires --ckpt")
        return 2
    model, state = _restore(cfg, Path(flags["ckpt"]))
    encoded = prepare_cohort(cfg, int(state["seed"]))
    result = predict_patient(model, encoded, int(flags.get("patient", "0")), torch.device("cpu"))
    destination = Path(flags.get("out", "trace.json"))
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _LOG.info("wrote trajectory to %s", destination)
    return 0


COMMANDS: dict[str, tuple[Handler, str]] = {
    "fit": (cmd_fit, "train across configured seeds and write checkpoints"),
    "evaluate": (cmd_evaluate, "score a checkpoint on the held-out split"),
    "infer": (cmd_infer, "predict risk and dynamical regime for one patient"),
    "export-trace": (cmd_export_trace, "write a single predicted trajectory to a file"),
}


def _usage() -> str:
    lines = [
        "usage: physmel <command> [--config PATH] [--ckpt PATH] [key=value ...]",
        "",
        "commands:",
    ]
    lines.extend(f"  {name:<14} {help_text}" for name, (_, help_text) in COMMANDS.items())
    return "\n".join(lines)


def _parse(tokens: list[str]) -> tuple[dict[str, str], list[str]]:
    flags: dict[str, str] = {}
    overrides: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            body = token[2:]
            if "=" in body:
                key, value = body.split("=", 1)
                flags[key] = value
            else:
                index += 1
                flags[body] = tokens[index] if index < len(tokens) else ""
        elif "=" in token:
            overrides.append(token)
        index += 1
    return flags, overrides


def dispatch(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help", "help"}:
        print(_usage())
        return 0
    name = argv[0]
    entry = COMMANDS.get(name)
    if entry is None:
        _LOG.error("unknown command '%s'", name)
        print(_usage())
        return 2
    handler, _ = entry
    flags, overrides = _parse(argv[1:])
    return handler(flags, overrides)
