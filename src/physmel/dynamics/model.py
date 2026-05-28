from __future__ import annotations

import torch
from torch import nn

from physmel.dynamics.blend import AttentionPool, GatedFusion, TmeAnchor
from physmel.dynamics.flux import DynamicsField, FreeNeuralField, LotkaVolterraField
from physmel.dynamics.integrator import TrajectorySolver
from physmel.dynamics.path import trajectory_features
from physmel.dynamics.rates import OdeParameterHead
from physmel.feeds.records import Batch, WorldOutput
from physmel.namelist.spec import ModelCfg

_DYNAMIC_MODES = {"physics", "neural_ode", "neural_ode_matched"}


class WorldModel(nn.Module):
    def __init__(self, cfg: ModelCfg, solver: TrajectorySolver) -> None:
        super().__init__()
        self.cfg = cfg
        self.solver = solver
        self.integrate_dynamics = cfg.use_trajectory and cfg.dynamics in _DYNAMIC_MODES

        self.attention = (
            AttentionPool(cfg.path_embed_dim, cfg.attn_hidden, cfg.path_slide_dim)
            if cfg.use_pathology
            else None
        )
        self.fusion = GatedFusion(cfg.path_slide_dim, cfg.gen_embed_dim, cfg.latent_dim)
        self.tme_anchor = TmeAnchor() if cfg.use_tme_anchor else None
        self.param_head = OdeParameterHead(cfg.latent_dim)

        field: DynamicsField | None
        if cfg.dynamics == "physics":
            field = LotkaVolterraField(cfg.latent_dim, cfg.residual_hidden, cfg.use_residual)
        elif cfg.dynamics in {"neural_ode", "neural_ode_matched"}:
            field = FreeNeuralField(cfg.latent_dim, cfg.residual_hidden)
        else:
            field = None
        self.field = field

        self.cox_head = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.n_traj_features, cfg.cox_hidden),
            nn.GELU(),
            nn.Linear(cfg.cox_hidden, 1, bias=False),
        )

        times = torch.linspace(0.0, cfg.t_max, cfg.n_eval_points)
        self.register_buffer("times", times)
        self.register_buffer("t_thresh", torch.tensor(1.0))

    def set_threshold(self, value: float) -> None:
        with torch.no_grad():
            self.get_buffer("t_thresh").fill_(value)

    def _encode(self, batch: Batch) -> torch.Tensor:
        slide = None
        if self.attention is not None and batch.path_patches is not None:
            slide = self.attention(batch.path_patches)
        genomics = batch.gen_embedding if self.cfg.use_genomics else None
        device = batch.tme.device
        z0: torch.Tensor = self.fusion(slide, genomics, batch.size, device)
        if self.tme_anchor is not None:
            anchored = self.tme_anchor(batch.tme)
            z0 = torch.cat([anchored, z0[:, 2:]], dim=1)
        return z0

    def initial_state(self, batch: Batch) -> torch.Tensor:
        return self._encode(batch)

    def _residual_norm(self, device: torch.device) -> torch.Tensor:
        if self.field is None:
            return torch.zeros((), device=device)
        params = self.field.regularized_parameters()
        if not params:
            return torch.zeros((), device=device)
        return torch.stack([p.pow(2).sum() for p in params]).sum()

    def forward(self, batch: Batch) -> WorldOutput:
        device = batch.tme.device
        times = self.get_buffer("times")
        z0 = self._encode(batch)
        ode_params = self.param_head(z0)
        residual_norm = self._residual_norm(device)

        if self.integrate_dynamics and self.field is not None:
            field = self.field

            def closure(t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
                return field.derivative(state, ode_params)

            trajectory = self.solver.integrate(closure, z0, times)
            tumor_immune = trajectory[:, :, :2]
            features = trajectory_features(
                tumor_immune,
                times,
                ode_params[:, 1],
                float(self.get_buffer("t_thresh").item()),
                self.cfg.t_max,
            )
        else:
            tumor_immune = z0[:, :2].unsqueeze(1)
            features = torch.zeros(batch.size, self.cfg.n_traj_features, device=device)

        risk = self.cox_head(torch.cat([z0, features], dim=1)).squeeze(1)
        return WorldOutput(
            risk=risk,
            z0=z0,
            ode_params=ode_params,
            trajectory=tumor_immune,
            times=times,
            traj_features=features,
            residual_sq_norm=residual_norm,
        )
