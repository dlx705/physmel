from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from physmel.feeds.records import BiologicalSample, EncodedCohort, FloatArray, IntArray
from physmel.namelist.spec import DataCfg, ModelCfg


@runtime_checkable
class FeatureEncoder(Protocol):
    path_embed_dim: int
    gen_embed_dim: int

    def encode(self, samples: list[BiologicalSample], seed: int) -> EncodedCohort: ...


def _labels(
    samples: list[BiologicalSample], uniform_tme: bool = False
) -> dict[str, FloatArray | IntArray]:
    if uniform_tme:
        tme = np.full((len(samples), 2), 0.5, dtype=np.float64)
    else:
        tme = np.array([[s.promoting, s.opposing] for s in samples], dtype=np.float64)
    return {
        "tme": tme,
        "baseline_tumor": np.array([s.baseline_tumor for s in samples], dtype=np.float64),
        "subtype": np.array([s.subtype for s in samples], dtype=np.int64),
        "t_os": np.array([s.t_os for s in samples], dtype=np.float64),
        "e_os": np.array([s.e_os for s in samples], dtype=np.int64),
        "t_mfs": np.array([s.t_mfs for s in samples], dtype=np.float64),
        "e_mfs": np.array([s.e_mfs for s in samples], dtype=np.int64),
    }


class StructuredEncoder:
    def __init__(self, model: ModelCfg, data: DataCfg, has_pathology: bool, has_genomics: bool):
        self.path_embed_dim = model.path_embed_dim
        self.gen_embed_dim = model.gen_embed_dim
        self.n_patches = data.n_patches
        self.n_factors = data.n_factors
        self.noise_scale = data.noise_scale
        self.uniform_tme = data.uniform_tme
        self.has_pathology = has_pathology
        self.has_genomics = has_genomics

    def encode(self, samples: list[BiologicalSample], seed: int) -> EncodedCohort:
        rng = np.random.default_rng(seed)
        factors = np.stack([s.factor for s in samples]).astype(np.float64)
        n = factors.shape[0]
        scale = 1.0 / np.sqrt(self.n_factors)
        labels = _labels(samples, self.uniform_tme)

        path_patches: FloatArray | None = None
        if self.has_pathology:
            w_path = rng.standard_normal((self.n_factors, self.path_embed_dim)) * scale
            centroid = factors @ w_path
            noise = rng.standard_normal((n, self.n_patches, self.path_embed_dim)) * self.noise_scale
            path_patches = (centroid[:, None, :] + noise).astype(np.float64)

        gen_embedding: FloatArray | None = None
        if self.has_genomics:
            w_gen = rng.standard_normal((self.n_factors, self.gen_embed_dim)) * scale
            gen_noise = rng.standard_normal((n, self.gen_embed_dim)) * self.noise_scale
            gen_embedding = (factors @ w_gen + gen_noise).astype(np.float64)

        return EncodedCohort(
            patient_ids=[s.patient_id for s in samples],
            path_patches=path_patches,
            gen_embedding=gen_embedding,
            tme=labels["tme"].astype(np.float64),
            baseline_tumor=labels["baseline_tumor"].astype(np.float64),
            subtype=labels["subtype"].astype(np.int64),
            t_os=labels["t_os"].astype(np.float64),
            e_os=labels["e_os"].astype(np.int64),
            t_mfs=labels["t_mfs"].astype(np.float64),
            e_mfs=labels["e_mfs"].astype(np.int64),
        )


class ManifestEncoder:
    def __init__(self, manifest_path: str, model: ModelCfg, uniform_tme: bool = False):
        self.uniform_tme = uniform_tme
        archive = dict(np.load(Path(manifest_path), allow_pickle=False))
        self._patches = archive.get("path_patches")
        self._genomics = archive.get("gen_embedding")
        self.path_embed_dim = (
            int(self._patches.shape[-1]) if self._patches is not None else model.path_embed_dim
        )
        self.gen_embed_dim = (
            int(self._genomics.shape[-1]) if self._genomics is not None else model.gen_embed_dim
        )

    def encode(self, samples: list[BiologicalSample], seed: int) -> EncodedCohort:
        labels = _labels(samples, self.uniform_tme)
        patches = None if self._patches is None else self._patches.astype(np.float64)
        genomics = None if self._genomics is None else self._genomics.astype(np.float64)
        return EncodedCohort(
            patient_ids=[s.patient_id for s in samples],
            path_patches=patches,
            gen_embedding=genomics,
            tme=labels["tme"].astype(np.float64),
            baseline_tumor=labels["baseline_tumor"].astype(np.float64),
            subtype=labels["subtype"].astype(np.int64),
            t_os=labels["t_os"].astype(np.float64),
            e_os=labels["e_os"].astype(np.int64),
            t_mfs=labels["t_mfs"].astype(np.float64),
            e_mfs=labels["e_mfs"].astype(np.int64),
        )


def build_encoder(
    model: ModelCfg, data: DataCfg, has_pathology: bool, has_genomics: bool
) -> FeatureEncoder:
    if data.manifest_path is not None:
        return ManifestEncoder(data.manifest_path, model, data.uniform_tme)
    return StructuredEncoder(model, data, has_pathology, has_genomics)
