"""YAML / dataclass experiment configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml


@dataclass
class DataConfig:
    source: str = "lerobot"  # "lerobot" or "synthetic"
    repo_id: str = "lerobot/pusht"
    revision: str | None = "v3.0"
    root: str | None = None
    episodes: list[int] | None = None
    max_episodes: int | None = None
    image_keys: list[str] | None = None  # None = all cameras
    image_size: int = 96
    frame_skip: int = 1
    horizon: int = 4
    video_backend: str = "pyav"
    num_workers: int = 0
    normalize_state_action: bool = True
    augment: bool = False
    # Synthetic dataset knobs (CPU tests / smoke without the Hub).
    synthetic_episodes: int = 8
    synthetic_length: int = 24
    synthetic_state_dim: int = 2
    synthetic_action_dim: int = 2


@dataclass
class ModelConfig:
    encoder: str = "cnn"  # cnn | vit_tiny | vit_small | dinov2_small
    embed_dim: int = 128
    predictor_hidden: int = 256
    predictor_layers: int = 2
    cnn_channels: list[int] = field(default_factory=lambda: [32, 64, 128])
    vit_patch_size: int = 8
    vit_depth: int | None = None
    vit_heads: int | None = None
    freeze_encoder: bool = False
    dropout: float = 0.0


@dataclass
class LossConfig:
    pred_weight: float = 1.0
    var_weight: float = 1.0
    cov_weight: float = 0.04
    var_target: float = 1.0
    no_action_weight: float = 0.25
    inv_dyn_weight: float = 0.25
    action_contrast_weight: float = 0.5
    action_contrast_margin: float = 0.02
    visual_state_weight: float = 1.0
    next_state_weight: float = 1.0


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema_tau: float = 0.996
    ema_tau_end: float = 0.999
    amp: bool = True
    amp_dtype: str = "auto"  # auto | fp16 | bf16 | fp32
    seed: int = 0
    device: str = "auto"
    log_every: int = 20
    ckpt_every: int = 200
    eval_every: int = 0
    checkpoint_dir: str = "outputs/checkpoints"
    log_dir: str = "outputs/logs"
    resume: bool = True
    wandb: bool = False
    wandb_project: str = "jepa-wm"
    max_grad_norm: float = 1.0
    clip_actions: bool = True


@dataclass
class EvalConfig:
    batch_size: int = 32
    max_batches: int = 50
    horizons: list[int] | None = None
    probe_ridge: float = 1e-2
    planning: bool = False
    planning_episodes: int = 4
    cem_iters: int = 4
    cem_samples: int = 64
    cem_elites: int = 8
    output_dir: str = "outputs/eval"


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _convert(value: Any, annotation: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        inner = args[0] if args else Any
        return [_convert(v, inner) for v in value]
    if origin is not None and type(None) in get_args(annotation):
        inner = [a for a in get_args(annotation) if a is not type(None)][0]
        return _convert(value, inner)
    if is_dataclass(annotation) and isinstance(value, dict):
        return _from_dict(annotation, value)
    return value


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    valid = {f.name for f in fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    for f in fields(cls):
        if f.name not in data:
            continue
        kwargs[f.name] = _convert(data[f.name], hints.get(f.name, f.type))
    return cls(**kwargs)


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load a YAML config and apply dotted CLI overrides such as train.steps=10."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a mapping")
    cfg = _from_dict(ExperimentConfig, raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, value = item.split("=", 1)
        _set_dotted(cfg, key, yaml.safe_load(value))
    return cfg


def _set_dotted(obj: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = obj
    for part in parts[:-1]:
        if not hasattr(cur, part):
            raise ValueError(f"Unknown config path {dotted}")
        cur = getattr(cur, part)
    leaf = parts[-1]
    if not hasattr(cur, leaf):
        raise ValueError(f"Unknown config path {dotted}")
    setattr(cur, leaf, value)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
