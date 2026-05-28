from __future__ import annotations

import numpy as np
import torch

from physmel.archive.entropy import set_seed
from physmel.feeds.intake import batches_from_cohort
from physmel.forecast.assemble import assemble_model, prepare_cohort
from physmel.namelist.spec import DataCfg, ExperimentCfg, ModelCfg

EXPECTED_RISK = [0.044450, 0.047370, 0.072852, 0.013655, 0.031125, 0.026393]


def _fixed_experiment() -> ExperimentCfg:
    return ExperimentCfg(
        name="regression",
        model=ModelCfg(
            latent_dim=10,
            path_embed_dim=16,
            path_slide_dim=12,
            gen_embed_dim=12,
            attn_hidden=6,
            residual_hidden=8,
            cox_hidden=8,
            t_max=12.0,
            n_eval_points=6,
            solver="rk4",
            rk4_steps=10,
        ),
        data=DataCfg(cohort="tcga_skcm", n_patients=12, n_patches=4, n_factors=6),
    )


def test_forward_pass_matches_snapshot() -> None:
    cfg = _fixed_experiment()
    set_seed(0)
    model = assemble_model(cfg)
    model.set_threshold(0.5)
    encoded = prepare_cohort(cfg, 0)
    batch = next(
        batches_from_cohort(
            encoded,
            np.arange(6, dtype=np.int64),
            batch_size=6,
            target="os",
            device=torch.device("cpu"),
            shuffle=False,
            seed=0,
        )
    )
    with torch.no_grad():
        risk = model(batch).risk.cpu().numpy().astype(float)
    np.testing.assert_allclose(risk, np.array(EXPECTED_RISK), atol=1e-4)
