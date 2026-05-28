from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from physmel.archive.store import atomic_torch_save


@runtime_checkable
class ArtifactSink(Protocol):
    root: Path

    def save_checkpoint(self, state: dict[str, Any], path: Path) -> None: ...

    def load_checkpoint(self, path: Path) -> dict[str, Any]: ...

    def record(self, channel: str, payload: dict[str, Any]) -> None: ...


class FileSink:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, state: dict[str, Any], path: Path) -> None:
        atomic_torch_save(state, path)

    def load_checkpoint(self, path: Path) -> dict[str, Any]:
        loaded = torch.load(path, map_location="cpu")
        if not isinstance(loaded, dict):
            raise TypeError("checkpoint payload must be a mapping")
        return loaded

    def record(self, channel: str, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, sort_keys=True)
        with (self.root / f"{channel}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
