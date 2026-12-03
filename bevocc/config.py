"""Configuration loading and validation.

Configurations remain plain Python dictionaries for compatibility with the
original project, but they are validated before any model or dataset is built.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a BEV-Occ configuration is missing or inconsistent."""


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing required configuration key: {context}.{key}")
    return mapping[key]


def _validate_bound(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{name} must be [minimum, maximum, resolution].")
    lower, upper, resolution = value
    if not all(isinstance(v, (int, float)) for v in value):
        raise ConfigError(f"{name} values must be numeric, got {value!r}.")
    if upper <= lower or resolution <= 0:
        raise ConfigError(f"{name} must satisfy maximum > minimum and resolution > 0.")
    cells = (upper - lower) / resolution
    if abs(cells - round(cells)) > 1e-6:
        raise ConfigError(f"{name} range must be exactly divisible by its resolution.")
    return float(lower), float(upper), float(resolution)


def validate_config(config: Any) -> dict[str, Any]:
    """Validate and return a BEV-Occ configuration dictionary."""
    if not isinstance(config, dict):
        raise ConfigError("The configuration must define a top-level dict named 'config'.")

    for section in ("model", "data", "training", "evaluation"):
        value = _require(config, section, "config")
        if not isinstance(value, dict):
            raise ConfigError(f"config.{section} must be a dictionary.")

    model = config["model"]
    for key in (
        "image_feat_dim", "depth_channels", "depth_min", "depth_max",
        "bev_x_bound", "bev_y_bound", "bev_z_bound", "bev_encoder_channels",
        "use_temporal", "temporal_hidden_dim", "occupancy_classes",
    ):
        _require(model, key, "config.model")

    for name in ("bev_x_bound", "bev_y_bound", "bev_z_bound"):
        _validate_bound(model[name], f"config.model.{name}")
    if model["depth_channels"] <= 0 or model["image_feat_dim"] <= 0:
        raise ConfigError("Depth and image feature channel counts must be positive.")
    if model["depth_max"] <= model["depth_min"]:
        raise ConfigError("config.model.depth_max must be greater than depth_min.")
    if len(model["bev_encoder_channels"]) != 3 or any(
        not isinstance(c, int) or c <= 0 for c in model["bev_encoder_channels"]
    ):
        raise ConfigError("config.model.bev_encoder_channels must contain three positive integers.")
    if model["occupancy_classes"] != 1:
        raise ConfigError(
            "The model uses one occupancy logit; Phase 2 represents UNKNOWN with a valid mask."
        )
    if not isinstance(model.get("backbone_pretrained", False), bool):
        raise ConfigError("config.model.backbone_pretrained must be true or false.")

    data = config["data"]
    for key in (
        "dataroot", "version", "train_split", "val_split", "cameras",
        "input_size", "gt_dir", "num_sweeps",
    ):
        _require(data, key, "config.data")
    if not data["cameras"]:
        raise ConfigError("config.data.cameras must contain at least one camera name.")
    if not isinstance(data["input_size"], (tuple, list)) or len(data["input_size"]) != 2:
        raise ConfigError("config.data.input_size must be (height, width).")
    if any(not isinstance(v, int) or v <= 0 for v in data["input_size"]):
        raise ConfigError("config.data.input_size dimensions must be positive integers.")
    if data["num_sweeps"] != 1:
        raise ConfigError(
            "Phase 2 supervision requires config.data.num_sweeps=1; dynamic-object "
            "compensation for multi-sweep labels is not implemented."
        )

    training = config["training"]
    for key in (
        "epochs", "batch_size", "num_workers", "optimizer", "lr", "weight_decay",
        "backbone_lr_multiplier",
        "warmup_epochs", "min_lr", "use_amp", "freeze_batch_norm", "grad_clip",
        "accumulation_steps",
        "distance_weight_alpha", "bce_pos_weight", "deep_supervision_weights",
        "save_every", "checkpoint_dir",
    ):
        _require(training, key, "config.training")
    for key in ("epochs", "batch_size", "accumulation_steps", "save_every"):
        if not isinstance(training[key], int) or training[key] <= 0:
            raise ConfigError(f"config.training.{key} must be a positive integer.")
    if len(training["deep_supervision_weights"]) != len(model["bev_encoder_channels"]):
        raise ConfigError("Deep-supervision weights must match the three BEV encoder scales.")
    if training["lr"] <= 0 or training["min_lr"] < 0 or training["min_lr"] > training["lr"]:
        raise ConfigError("Learning rates must satisfy 0 <= min_lr <= lr.")
    if training["backbone_lr_multiplier"] <= 0:
        raise ConfigError("config.training.backbone_lr_multiplier must be positive.")
    if not isinstance(training["freeze_batch_norm"], bool):
        raise ConfigError("config.training.freeze_batch_norm must be true or false.")
    if model["use_temporal"] and training["batch_size"] != 1:
        raise ConfigError(
            "Stateful temporal training currently requires config.training.batch_size=1 "
            "to preserve scene ordering and one hidden state per stream."
        )

    evaluation = config["evaluation"]
    threshold = _require(evaluation, "iou_threshold", "config.evaluation")
    bins = _require(evaluation, "distance_bins", "config.evaluation")
    if not 0 < threshold < 1:
        raise ConfigError("config.evaluation.iou_threshold must be between 0 and 1.")
    if len(bins) < 2 or any(b <= a for a, b in zip(bins, bins[1:])):
        raise ConfigError("config.evaluation.distance_bins must be strictly increasing.")

    return config


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a Python configuration file."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"Configuration file does not exist: {path}")
    spec = importlib.util.spec_from_file_location("bevocc_user_config", path)
    if spec is None or spec.loader is None:
        raise ConfigError(f"Unable to load configuration module: {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ConfigError(f"Failed to execute configuration {path}: {exc}") from exc
    if not hasattr(module, "config"):
        raise ConfigError(f"Configuration {path} must define a variable named 'config'.")
    return validate_config(module.config)


def bev_grid_shape(config: dict[str, Any]) -> tuple[int, int]:
    """Return the canonical tensor shape ``(y cells, x cells)``."""
    model = config["model"]
    x = _validate_bound(model["bev_x_bound"], "config.model.bev_x_bound")
    y = _validate_bound(model["bev_y_bound"], "config.model.bev_y_bound")
    nx = int(round((x[1] - x[0]) / x[2]))
    ny = int(round((y[1] - y[0]) / y[2]))
    return ny, nx
