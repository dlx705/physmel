from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, get_args, get_origin, get_type_hints

PathEncoder = Literal["uni", "conch", "resnet50", "handcrafted"]
GenEncoder = Literal["scgpt", "pca", "handcrafted"]
Dynamics = Literal["physics", "neural_ode", "neural_ode_matched", "static", "pool"]
SolverKind = Literal["dopri5", "rk4"]
Cohort = Literal["tcga_skcm", "gse65904", "gse19234"]
DeviceKind = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True)
class ModelCfg:
    latent_dim: int = 128
    path_embed_dim: int = 768
    path_slide_dim: int = 256
    gen_embed_dim: int = 512
    attn_hidden: int = 128
    residual_hidden: int = 64
    cox_hidden: int = 64
    n_traj_features: int = 7
    path_encoder: PathEncoder = "uni"
    gen_encoder: GenEncoder = "scgpt"
    dynamics: Dynamics = "physics"
    use_pathology: bool = True
    use_genomics: bool = True
    use_residual: bool = True
    use_tme_anchor: bool = True
    use_trajectory: bool = True
    t_max: float = 365.0
    n_eval_points: int = 100
    solver: SolverKind = "dopri5"
    rtol: float = 1e-4
    atol: float = 1e-5
    rk4_steps: int = 60
    c_min: float = 0.0
    c_max: float = 2.0


@dataclass(frozen=True)
class DataCfg:
    cohort: Cohort = "tcga_skcm"
    n_patients: int = 470
    n_patches: int = 64
    n_genes: int = 2000
    n_factors: int = 12
    censoring_rate: float = 0.45
    noise_scale: float = 0.35
    uniform_tme: bool = False
    manifest_path: str | None = None
    val_fraction: float = 0.2


@dataclass(frozen=True)
class TrainCfg:
    epochs: int = 200
    warmup_epochs: int = 10
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 1e-4
    weight_decay: float = 1e-5
    lambda_phys: float = 0.1
    lambda_reg: float = 0.01
    w_positivity: float = 1.0
    w_bounded_growth: float = 1.0
    w_bounded_activity: float = 1.0
    amp: bool = False
    max_grad_norm: float | None = None
    n_folds: int = 5
    seeds: tuple[int, ...] = (42, 123, 456, 789, 1024)
    max_steps: int | None = None
    target: Literal["os", "mfs"] = "os"
    device: DeviceKind = "auto"
    log_every: int = 20


@dataclass(frozen=True)
class EvalCfg:
    horizons_days: tuple[float, ...] = (365.0, 1095.0, 1825.0)
    n_bootstrap: int = 1000
    n_permutations: int = 10000
    t_thresh_percentile: float = 75.0
    bootstrap_seed: int = 7


@dataclass(frozen=True)
class ExperimentCfg:
    name: str = "main"
    notes: str = ""
    output_dir: str = "runs"
    smoke: bool = False
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)


def _coerce(value: Any, annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is Literal:
        return value
    if origin is tuple:
        item_types = [a for a in get_args(annotation) if a is not Ellipsis]
        item_type = item_types[0] if item_types else int
        items = value.split(",") if isinstance(value, str) else value
        return tuple(_coerce(v, item_type) for v in items if v != "")
    if origin is not None:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if value is None:
            return None
        return _coerce(value, args[0]) if args else value
    if annotation is bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if annotation is int:
        return int(value)
    if annotation is float:
        return float(value)
    if annotation is str:
        return str(value)
    return value


def build_dataclass(cls: type[Any], payload: dict[str, Any]) -> Any:
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for key, raw in payload.items():
        if key not in hints:
            raise KeyError(f"unknown config field '{key}' for {cls.__name__}")
        annotation = hints[key]
        if is_dataclass(annotation) and isinstance(raw, dict):
            kwargs[key] = build_dataclass(annotation, raw)
        else:
            kwargs[key] = _coerce(raw, annotation)
    return cls(**kwargs)


def to_dict(cfg: Any) -> dict[str, Any]:
    if not is_dataclass(cfg) or isinstance(cfg, type):
        raise TypeError("to_dict expects a dataclass instance")
    out: dict[str, Any] = {}
    for spec in fields(cfg):
        value = getattr(cfg, spec.name)
        if is_dataclass(value) and not isinstance(value, type):
            out[spec.name] = to_dict(value)
        elif isinstance(value, tuple):
            out[spec.name] = list(value)
        else:
            out[spec.name] = value
    return out
