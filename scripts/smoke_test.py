#!/usr/bin/env python3
"""Offline synthetic end-to-end smoke test for BEV-Occ."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch

# Avoid severe small-tensor thread oversubscription on constrained WSL CPUs.
torch.set_num_threads(min(4, torch.get_num_threads()))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bevocc.config import validate_config
from bevocc.logging_utils import configure_logging
from bevocc.models import BEVOcc

LOGGER = logging.getLogger("bevocc.smoke")


def synthetic_config(use_temporal=False):
    return validate_config({
        "model": {
            "backbone": "efficientnet-b4", "backbone_pretrained": False,
            "image_feat_dim": 32, "depth_channels": 4,
            "depth_min": 1.0, "depth_max": 5.0,
            "bev_x_bound": [-4.0, 4.0, 1.0], "bev_y_bound": [-2.0, 2.0, 1.0],
            "bev_z_bound": [-3.0, 3.0, 6.0], "bev_encoder_channels": [8, 16, 32],
            "use_temporal": use_temporal, "temporal_hidden_dim": 16, "occupancy_classes": 1,
        },
        "data": {
            "dataroot": "unused", "version": "synthetic", "train_split": "train",
            "val_split": "val", "cameras": ["SYNTHETIC_FRONT", "SYNTHETIC_REAR"],
            "input_size": (64, 128), "gt_dir": "unused", "num_sweeps": 1,
        },
        "training": {
            "epochs": 1, "batch_size": 1, "num_workers": 0, "optimizer": "adamw",
            "lr": 2e-4, "backbone_lr_multiplier": 1.0,
            "weight_decay": 1e-2, "scheduler": "cosine",
            "warmup_epochs": 0, "min_lr": 1e-6, "use_amp": False,
            "freeze_batch_norm": False, "grad_clip": 5.0,
            "accumulation_steps": 1, "distance_weight_alpha": 1.0,
            "bce_pos_weight": 2.5, "deep_supervision_weights": [1.0, 0.5, 0.25],
            "save_every": 1, "checkpoint_dir": "unused",
        },
        "evaluation": {"iou_threshold": 0.5, "distance_bins": [0, 1, 2, 3]},
    })


def run_smoke_test():
    torch.manual_seed(0)
    model = BEVOcc(synthetic_config()).cpu().eval()
    batch_size, cameras, height, width = 1, 2, 64, 128
    intrinsics = torch.eye(3).view(1, 1, 3, 3).repeat(batch_size, cameras, 1, 1)
    intrinsics[:, :, 0, 0] = intrinsics[:, :, 1, 1] = 80.0
    intrinsics[:, :, 0, 2], intrinsics[:, :, 1, 2] = width / 2, height / 2
    extrinsics = torch.eye(4).view(1, 1, 4, 4).repeat(batch_size, cameras, 1, 1)
    extrinsics[:, 1, 0, 3] = 0.5
    batch = {
        "images": torch.randn(batch_size, cameras, 3, height, width),
        "intrinsics": intrinsics, "extrinsics": extrinsics,
    }
    with torch.no_grad():
        output = model(batch)

    expected = (batch_size, 1, 4, 8)
    shapes = [tuple(pred.shape) for pred in output["predictions"]]
    if shapes != [expected, expected, expected]:
        raise AssertionError(f"Unexpected prediction shapes: {shapes}; expected {expected}.")
    if not all(torch.isfinite(pred).all() for pred in output["predictions"]):
        raise AssertionError("Synthetic forward pass produced non-finite predictions.")
    depth_sums = output["depth"].sum(dim=2)
    if not torch.allclose(depth_sums, torch.ones_like(depth_sums), atol=1e-5):
        raise AssertionError("Depth probabilities do not sum to one.")
    return {
        "prediction_shapes": shapes, "depth_shape": tuple(output["depth"].shape),
        "hidden_shape": tuple(output["hidden"].shape), "device": str(output["hidden"].device),
    }


def main():
    configure_logging("INFO")
    LOGGER.info("Synthetic smoke test passed: %s", run_smoke_test())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
