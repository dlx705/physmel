from __future__ import annotations

import numpy as np
import pytest
import torch

from physmel.feeds.intake import batches_from_cohort
from physmel.feeds.records import Batch
from physmel.forecast.assemble import assemble_model, prepare_cohort
from physmel.namelist.spec import DataCfg, EvalCfg, ExperimentCfg, ModelCfg, TrainCfg


def tiny_model(**overrides: object) -> ModelCfg:
    base = dict(
        latent_dim=12,
        path_embed_dim=20,
        path_slide_dim=14,
        gen_embed_dim=16,
        attn_hidden=8,
        residual_hidden=12,
        cox_hidden=12,
        t_max=14.0,
        n_eval_points=8,
        solver="rk4",
        rk4_steps=21,
    )
    base.update(overrides)
    return ModelCfg(**base)  # type: ignore[arg-type]


def tiny_experiment(n_patients: int = 40, **model_overrides: object) -> ExperimentCfg:
    return ExperimentCfg(
        name="test",
        model=tiny_model(**model_overrides),
        data=DataCfg(cohort="tcga_skcm", n_patients=n_patients, n_patches=5, n_factors=8),
        train=TrainCfg(
            epochs=1, warmup_epochs=0, batch_size=16, seeds=(0,), device="cpu", max_grad_norm=1.0
        ),
        eval=EvalCfg(horizons_days=(14.0,), n_bootstrap=40, n_permutations=64),
    )


@pytest.fixture
def cpu() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def experiment() -> ExperimentCfg:
    return tiny_experiment()


@pytest.fixture
def one_batch(experiment: ExperimentCfg, cpu: torch.device) -> Batch:
    encoded = prepare_cohort(experiment, seed=0)
    indices = np.arange(min(24, len(encoded)), dtype=np.int64)
    batch = next(
        batches_from_cohort(
            encoded,
            indices,
            batch_size=indices.size,
            target="os",
            device=cpu,
            shuffle=False,
            seed=0,
        )
    )
    return batch


@pytest.fixture
def model(experiment: ExperimentCfg):  # type: ignore[no-untyped-def]
    torch.manual_seed(0)
    built = assemble_model(experiment)
    built.set_threshold(0.5)
    return built
