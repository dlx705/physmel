from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from physmel.archive.entropy import set_seed
from physmel.archive.hardware import resolve_device
from physmel.archive.journal import get_logger
from physmel.archive.sink import ArtifactSink
from physmel.dynamics.hazard import cox_partial_likelihood
from physmel.dynamics.model import WorldModel
from physmel.dynamics.penalties import physics_penalty
from physmel.feeds.intake import batches_from_cohort, cohort_threshold
from physmel.feeds.records import EncodedCohort
from physmel.forecast.assemble import assemble_model, prepare_cohort, split_indices
from physmel.forecast.score import evaluate_split
from physmel.namelist.spec import ExperimentCfg, to_dict

_LOG = get_logger("train")


def _calibrate_threshold(
    model: WorldModel,
    encoded: EncodedCohort,
    indices: NDArray[np.int64],
    percentile: float,
    device: torch.device,
) -> None:
    initial: list[NDArray[np.float64]] = []
    with torch.no_grad():
        for batch in batches_from_cohort(
            encoded, indices, batch_size=128, target="os", device=device, shuffle=False, seed=0
        ):
            initial.append(
                model.initial_state(batch)[:, 0].detach().cpu().numpy().astype(np.float64)
            )
    model.set_threshold(cohort_threshold(np.concatenate(initial), percentile))


def train_experiment(cfg: ExperimentCfg, sink: ArtifactSink, seed: int) -> dict[str, Any]:
    set_seed(seed)
    device = resolve_device(cfg.train.device)
    encoded = prepare_cohort(cfg, seed)
    model = assemble_model(cfg).to(device)
    train_idx, val_idx = split_indices(len(encoded), cfg.data.val_fraction, seed)
    _calibrate_threshold(model, encoded, train_idx, cfg.eval.t_thresh_percentile, device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    n_batches = max(math.ceil(train_idx.size / cfg.train.batch_size), 1)
    total_steps = max(cfg.train.epochs * n_batches, 1)
    warmup_steps = cfg.train.warmup_epochs * n_batches

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    last_loss = 0.0

    for epoch in range(cfg.train.epochs):
        for batch in batches_from_cohort(
            encoded,
            train_idx,
            batch_size=cfg.train.batch_size,
            target=cfg.train.target,
            device=device,
            shuffle=True,
            seed=seed + epoch,
        ):
            output = model(batch)
            loss_cox = cox_partial_likelihood(output.risk, batch.time, batch.event)
            if model.integrate_dynamics:
                loss_phys = physics_penalty(
                    output.trajectory,
                    output.ode_params[:, 1],
                    cfg.model.c_min,
                    cfg.model.c_max,
                    cfg.train.w_positivity,
                    cfg.train.w_bounded_growth,
                    cfg.train.w_bounded_activity,
                )
            else:
                loss_phys = torch.zeros((), device=device)
            loss = (
                loss_cox
                + cfg.train.lambda_phys * loss_phys
                + cfg.train.lambda_reg * output.residual_sq_norm
            ) / cfg.train.grad_accum
            loss.backward()
            if (global_step + 1) % cfg.train.grad_accum == 0:
                if cfg.train.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            last_loss = float(loss.item()) * cfg.train.grad_accum
            global_step += 1
            sink.record(
                "train",
                {
                    "seed": seed,
                    "step": global_step,
                    "loss": last_loss,
                    "cox": float(loss_cox.item()),
                    "physics": float(loss_phys.item()),
                },
            )
            if global_step % cfg.train.log_every == 0:
                _LOG.info("seed=%d step=%d loss=%.4f", seed, global_step, last_loss)
            if cfg.train.max_steps is not None and global_step >= cfg.train.max_steps:
                break
        if cfg.train.max_steps is not None and global_step >= cfg.train.max_steps:
            break

    metrics = evaluate_split(model, encoded, val_idx, cfg, device)
    threshold = float(model.get_buffer("t_thresh").item())
    sink.save_checkpoint(
        {
            "model_state": model.state_dict(),
            "seed": seed,
            "threshold": threshold,
            "config": to_dict(cfg),
            "metrics": metrics,
        },
        sink.root / f"seed_{seed}.ckpt",
    )
    return {
        "seed": seed,
        "steps": global_step,
        "final_loss": last_loss,
        "val_cindex_os": metrics["cindex_os"],
        "val_cindex_mfs": metrics["cindex_mfs"],
    }
