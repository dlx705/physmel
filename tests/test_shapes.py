from __future__ import annotations

import torch

from physmel.dynamics.blend import AttentionPool, GatedFusion
from physmel.dynamics.rates import OdeParameterHead
from physmel.feeds.records import Batch, WorldOutput


def test_attention_pool_projects_to_slide_dim() -> None:
    pool = AttentionPool(patch_dim=20, attn_hidden=8, slide_dim=14)
    out = pool(torch.randn(6, 5, 20))
    assert out.shape == (6, 14)


def test_gated_fusion_handles_missing_modality() -> None:
    fusion = GatedFusion(slide_dim=14, gen_dim=16, latent_dim=12)
    both = fusion(torch.randn(4, 14), torch.randn(4, 16), 4, torch.device("cpu"))
    gen_only = fusion(None, torch.randn(4, 16), 4, torch.device("cpu"))
    path_only = fusion(torch.randn(4, 14), None, 4, torch.device("cpu"))
    assert both.shape == gen_only.shape == path_only.shape == (4, 12)


def test_parameter_head_emits_seven_positive_rates() -> None:
    head = OdeParameterHead(latent_dim=12)
    params = head(torch.randn(5, 12))
    assert params.shape == (5, 7)
    assert torch.all(params > 0)


def test_world_model_output_shapes(model, one_batch: Batch) -> None:  # type: ignore[no-untyped-def]
    output = model(one_batch)
    assert isinstance(output, WorldOutput)
    n = one_batch.size
    assert output.risk.shape == (n,)
    assert output.z0.shape == (n, model.cfg.latent_dim)
    assert output.ode_params.shape == (n, 7)
    assert output.trajectory.shape == (n, model.cfg.n_eval_points, 2)
    assert output.traj_features.shape == (n, model.cfg.n_traj_features)


def test_genomics_only_runs_without_pathology(experiment, cpu) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    from physmel.feeds.intake import batches_from_cohort
    from physmel.forecast.assemble import assemble_model, prepare_cohort
    from physmel.namelist.spec import DataCfg

    cfg = experiment
    cfg = type(cfg)(
        name=cfg.name,
        model=type(cfg.model)(**{**cfg.model.__dict__, "use_pathology": False}),
        data=DataCfg(cohort="gse65904", n_patients=30, n_patches=5, n_factors=8),
        train=cfg.train,
        eval=cfg.eval,
    )
    model = assemble_model(cfg)
    model.set_threshold(0.5)
    encoded = prepare_cohort(cfg, 0)
    batch = next(
        batches_from_cohort(
            encoded,
            np.arange(20, dtype=np.int64),
            batch_size=20,
            target="os",
            device=cpu,
            shuffle=False,
            seed=0,
        )
    )
    assert batch.path_patches is None
    assert model(batch).risk.shape == (20,)
