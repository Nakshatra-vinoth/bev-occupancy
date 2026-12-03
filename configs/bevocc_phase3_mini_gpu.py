"""Nominal six-camera Phase 3 mini baseline intended for a CUDA host."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path

_base_path = Path(__file__).with_name("bevocc_mini.py")
_spec = importlib.util.spec_from_file_location("bevocc_mini_base", _base_path)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Unable to load base configuration: {_base_path}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

config = deepcopy(_module.config)
config["data"]["dataroot"] = os.environ.get("BEVOCC_NUSCENES_ROOT", "data/nuscenes")
config["data"]["gt_dir"] = os.environ.get("BEVOCC_GT_DIR", "data/nuscenes/bev_gt")
config["model"]["use_temporal"] = False
config["model"]["backbone_pretrained"] = True
config["model"]["backbone_pretrained_source"] = (
    "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/"
    "efficientnet-b4-6ed6700e.pth"
)
config["model"]["backbone_pretrained_sha256"] = (
    "6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959"
)
config["training"].update(
    # bevocc_mini.py is a one-epoch smoke configuration. The official Phase 3
    # mini baseline restores the main configuration's 24-epoch schedule.
    epochs=24,
    # Batch two avoids the batch-one BatchNorm instability observed by the
    # CPU diagnostic; accumulation gives effective batch four.
    batch_size=2,
    accumulation_steps=2,
    num_workers=2,
    backbone_lr_multiplier=0.1,
    use_amp=True,
    freeze_batch_norm=False,
    # mini-train valid-cell FREE/OCCUPIED ratio; not tuned on mini-val.
    bce_pos_weight=7.630779091297536,
    checkpoint_dir="outputs/phase3/mini_gpu/checkpoints",
)
