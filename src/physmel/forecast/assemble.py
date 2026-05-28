from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from physmel.dynamics.integrator import build_solver
from physmel.dynamics.model import WorldModel
from physmel.feeds.encoding import build_encoder
from physmel.feeds.intake import SyntheticCohort
from physmel.feeds.records import EncodedCohort
from physmel.namelist.spec import ExperimentCfg


def assemble_model(cfg: ExperimentCfg) -> WorldModel:
    solver = build_solver(cfg.model)
    return WorldModel(cfg.model, solver)


def prepare_cohort(cfg: ExperimentCfg, seed: int) -> EncodedCohort:
    cohort = SyntheticCohort(cfg.data)
    samples = cohort.samples()
    encoder = build_encoder(cfg.model, cfg.data, cohort.has_pathology, cohort.has_genomics)
    return encoder.encode(samples, seed)


def split_indices(
    n: int, val_fraction: float, seed: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    order = np.random.default_rng(seed).permutation(n).astype(np.int64)
    n_val = max(int(round(n * val_fraction)), 1)
    return order[n_val:], order[:n_val]
