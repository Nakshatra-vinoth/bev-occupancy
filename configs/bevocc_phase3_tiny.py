"""Compact six-camera Phase 3 tiny-overfit configuration.

This preserves the BEV-Occ architecture while reducing feature/depth widths and
image resolution so a deterministic pipeline sanity test is practical on CPU.
Paths are resolved from environment variables and captured in the experiment
snapshot.
"""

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
config["data"]["dataroot"] = os.environ.get(
    "BEVOCC_NUSCENES_ROOT", "/mnt/c/Users/Nakshatra/Downloads/v1.0-mini"
)
config["data"]["gt_dir"] = os.environ.get(
    "BEVOCC_GT_DIR", "outputs/phase3/gt_v1_mini"
)
config["data"]["input_size"] = (128, 352)

config["model"]["image_feat_dim"] = 64
config["model"]["backbone_pretrained"] = True
config["model"]["backbone_pretrained_source"] = (
    "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/"
    "efficientnet-b4-6ed6700e.pth"
)
config["model"]["backbone_pretrained_sha256"] = (
    "6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959"
)
config["model"]["depth_channels"] = 32
config["model"]["bev_encoder_channels"] = [32, 64, 128]
config["model"]["use_temporal"] = False

config["training"].update(
    epochs=80,
    batch_size=2,
    num_workers=0,
    lr=1e-3,
    backbone_lr_multiplier=0.1,
    weight_decay=0.0,
    warmup_epochs=0,
    # A constant LR is intentional for a memorization diagnostic; cosine
    # decay in the first run reached its floor before the tiny set was fit.
    min_lr=1e-3,
    use_amp=False,
    freeze_batch_norm=False,
    accumulation_steps=1,
    distance_weight_alpha=0.0,
    # Computed from valid cells in the generated mini-train targets:
    # 3,214,542 FREE / 421,260 OCCUPIED = 7.630779.
    bce_pos_weight=7.630779091297536,
    save_every=5,
    checkpoint_dir="outputs/phase3/tiny_overfit/checkpoints",
)
