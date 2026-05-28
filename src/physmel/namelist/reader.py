from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from physmel.namelist.spec import ExperimentCfg, build_dataclass

_ENV_PREFIX = "PHYSMEL_"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _read_with_extends(path: Path, seen: frozenset[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"circular config extends at {resolved}")
    with resolved.open(encoding="utf-8") as handle:
        payload: dict[str, Any] = json.load(handle)
    parent = payload.pop("extends", None)
    if parent is None:
        return payload
    parent_path = (resolved.parent / parent).resolve()
    base = _read_with_extends(parent_path, seen | {resolved})
    return _deep_merge(base, payload)


def _set_dotted(payload: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cursor = payload
    for key in keys[:-1]:
        nxt = cursor.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[key] = nxt
        cursor = nxt
    cursor[keys[-1]] = value


def resolve_overrides(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override '{item}' must be key=value")
        key, value = item.split("=", 1)
        _set_dotted(out, key.strip(), value.strip())
    return out


def _env_overrides() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_key, value in os.environ.items():
        if not raw_key.startswith(_ENV_PREFIX):
            continue
        dotted = raw_key[len(_ENV_PREFIX) :].lower().replace("__", ".")
        _set_dotted(out, dotted, value)
    return out


def load_experiment(
    config_path: str | os.PathLike[str] | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    use_env: bool = True,
) -> ExperimentCfg:
    payload: dict[str, Any] = {}
    if config_path is not None:
        payload = _read_with_extends(Path(config_path), frozenset())
    if use_env:
        payload = _deep_merge(payload, _env_overrides())
    if overrides:
        payload = _deep_merge(payload, overrides)
    cfg = build_dataclass(ExperimentCfg, payload)
    assert isinstance(cfg, ExperimentCfg)
    return cfg
