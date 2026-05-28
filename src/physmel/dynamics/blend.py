from __future__ import annotations

import torch
from torch import nn


class AttentionPool(nn.Module):
    def __init__(self, patch_dim: int, attn_hidden: int, slide_dim: int) -> None:
        super().__init__()
        self.score_value = nn.Linear(patch_dim, attn_hidden, bias=False)
        self.score_weight = nn.Linear(attn_hidden, 1, bias=False)
        self.project = nn.Linear(patch_dim, slide_dim)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        logits = self.score_weight(torch.tanh(self.score_value(patches)))
        weights = torch.softmax(logits, dim=1)
        context = (weights * patches).sum(dim=1)
        pooled: torch.Tensor = self.project(context)
        return pooled


class TmeAnchor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.affine = nn.Linear(2, 2)
        with torch.no_grad():
            self.affine.weight.copy_(torch.eye(2))
            self.affine.bias.zero_()

    def forward(self, fractions: torch.Tensor) -> torch.Tensor:
        anchored: torch.Tensor = self.affine(fractions)
        return anchored


class GatedFusion(nn.Module):
    def __init__(self, slide_dim: int, gen_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.slide_dim = slide_dim
        self.gen_dim = gen_dim
        self.latent_dim = latent_dim
        self.path_proj = nn.Linear(slide_dim, latent_dim, bias=False)
        self.gen_proj = nn.Linear(gen_dim, latent_dim, bias=False)
        self.gate = nn.Linear(slide_dim + gen_dim, latent_dim)

    def forward(
        self,
        slide: torch.Tensor | None,
        genomics: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if slide is None:
            slide = torch.zeros(batch_size, self.slide_dim, device=device)
        if genomics is None:
            genomics = torch.zeros(batch_size, self.gen_dim, device=device)
        gate = torch.sigmoid(self.gate(torch.cat([slide, genomics], dim=1)))
        fused: torch.Tensor = gate * self.path_proj(slide) + (1.0 - gate) * self.gen_proj(genomics)
        return fused
