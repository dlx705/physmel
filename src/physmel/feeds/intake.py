from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from numpy.typing import NDArray

from physmel.feeds.records import Batch, BiologicalSample, EncodedCohort
from physmel.namelist.spec import DataCfg

_SUBTYPE_PROBS = (0.51, 0.31, 0.18)
_TIME_SCALE_DAYS = 1500.0


@runtime_checkable
class CohortSource(Protocol):
    name: str
    has_pathology: bool
    has_genomics: bool

    def samples(self) -> list[BiologicalSample]: ...


@dataclass(frozen=True)
class CohortSpec:
    n_patients: int
    has_pathology: bool
    has_genomics: bool


COHORT_SPECS: dict[str, CohortSpec] = {
    "tcga_skcm": CohortSpec(470, True, True),
    "gse65904": CohortSpec(214, False, True),
    "gse19234": CohortSpec(44, False, True),
}


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-value)))


def _stable_seed(name: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(name)) % (2**31)


class SyntheticCohort:
    def __init__(self, data: DataCfg) -> None:
        spec = COHORT_SPECS[data.cohort]
        self.name = data.cohort
        self.has_pathology = spec.has_pathology
        self.has_genomics = spec.has_genomics
        self._n_patients = data.n_patients
        self._n_factors = data.n_factors
        self._censoring = data.censoring_rate
        self._seed = _stable_seed(data.cohort)

    def samples(self) -> list[BiologicalSample]:
        rng = np.random.default_rng(self._seed)
        weights = rng.standard_normal(self._n_factors)
        out: list[BiologicalSample] = []
        for index in range(self._n_patients):
            factor = rng.standard_normal(self._n_factors)
            linear = 0.7 * float(factor @ weights)
            promoting = _sigmoid(0.8 * float(factor[0]) + 0.1)
            opposing = _sigmoid(0.8 * float(factor[1]) - 0.1)
            baseline = _sigmoid(0.6 * float(factor[2]))
            subtype = int(rng.choice(3, p=_SUBTYPE_PROBS))
            t_os, e_os = self._draw_event(rng, linear)
            t_mfs, e_mfs = self._draw_event(rng, linear + 0.3 * float(factor[3 % self._n_factors]))
            out.append(
                BiologicalSample(
                    patient_id=f"{self.name}-{index:04d}",
                    factor=factor.astype(np.float64),
                    promoting=promoting,
                    opposing=opposing,
                    baseline_tumor=baseline,
                    subtype=subtype,
                    t_os=t_os,
                    e_os=e_os,
                    t_mfs=t_mfs,
                    e_mfs=e_mfs,
                )
            )
        return out

    def _draw_event(self, rng: np.random.Generator, linear: float) -> tuple[float, int]:
        true_time = float(rng.exponential(_TIME_SCALE_DAYS * np.exp(-linear)))
        if rng.random() < self._censoring:
            return true_time * float(rng.uniform(0.2, 0.95)), 0
        return true_time, 1


def cohort_threshold(initial_tumor: NDArray[np.float64], percentile: float) -> float:
    return float(np.percentile(initial_tumor, percentile))


def batches_from_cohort(
    encoded: EncodedCohort,
    indices: NDArray[np.int64],
    *,
    batch_size: int,
    target: str,
    device: torch.device,
    shuffle: bool,
    seed: int,
) -> Iterator[Batch]:
    order = indices.copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    time_arr = encoded.t_os if target == "os" else encoded.t_mfs
    event_arr = encoded.e_os if target == "os" else encoded.e_mfs
    for start in range(0, order.shape[0], batch_size):
        chunk = order[start : start + batch_size]
        patches = (
            None
            if encoded.path_patches is None
            else torch.as_tensor(encoded.path_patches[chunk], dtype=torch.float32)
        )
        genomics = (
            None
            if encoded.gen_embedding is None
            else torch.as_tensor(encoded.gen_embedding[chunk], dtype=torch.float32)
        )
        batch = Batch(
            path_patches=patches,
            gen_embedding=genomics,
            tme=torch.as_tensor(encoded.tme[chunk], dtype=torch.float32),
            time=torch.as_tensor(time_arr[chunk], dtype=torch.float32),
            event=torch.as_tensor(event_arr[chunk], dtype=torch.float32),
            baseline_tumor=torch.as_tensor(encoded.baseline_tumor[chunk], dtype=torch.float32),
        )
        yield batch.to(device)
