from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BiologicalSample:
    patient_id: str
    factor: FloatArray
    promoting: float
    opposing: float
    baseline_tumor: float
    subtype: int
    t_os: float
    e_os: int
    t_mfs: float
    e_mfs: int


@dataclass(frozen=True)
class EncodedCohort:
    patient_ids: list[str]
    path_patches: FloatArray | None
    gen_embedding: FloatArray | None
    tme: FloatArray
    baseline_tumor: FloatArray
    subtype: IntArray
    t_os: FloatArray
    e_os: IntArray
    t_mfs: FloatArray
    e_mfs: IntArray

    def __len__(self) -> int:
        return len(self.patient_ids)


@dataclass(frozen=True)
class Batch:
    path_patches: torch.Tensor | None
    gen_embedding: torch.Tensor | None
    tme: torch.Tensor
    time: torch.Tensor
    event: torch.Tensor
    baseline_tumor: torch.Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            path_patches=None if self.path_patches is None else self.path_patches.to(device),
            gen_embedding=None if self.gen_embedding is None else self.gen_embedding.to(device),
            tme=self.tme.to(device),
            time=self.time.to(device),
            event=self.event.to(device),
            baseline_tumor=self.baseline_tumor.to(device),
        )

    @property
    def size(self) -> int:
        return int(self.tme.shape[0])


@dataclass(frozen=True)
class WorldOutput:
    risk: torch.Tensor
    z0: torch.Tensor
    ode_params: torch.Tensor
    trajectory: torch.Tensor
    times: torch.Tensor
    traj_features: torch.Tensor
    residual_sq_norm: torch.Tensor
