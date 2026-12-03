#!/usr/bin/env python3
"""Run one real-data CUDA forward/backward pass before full Phase 3 training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import torch
from torch.utils.data import DataLoader, Subset

from bevocc.config import bev_grid_shape, load_config
from bevocc.data import NuScenesBEVDataset, collate_fn, validate_nuscenes_layout
from bevocc.losses import MultiScaleLoss
from bevocc.models import BEVOcc


def memory_report(device):
    properties = torch.cuda.get_device_properties(device)
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "total_memory_bytes": properties.total_memory,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to mark the GPU smoke test as passed.")

    cfg = load_config(args.config)
    validate_nuscenes_layout(cfg["data"]["dataroot"], cfg["data"]["version"])
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(
        version=cfg["data"]["version"], dataroot=cfg["data"]["dataroot"], verbose=False
    )
    dataset = NuScenesBEVDataset(
        nusc, split=cfg["data"]["train_split"], config=cfg["data"],
        expected_bev_shape=bev_grid_shape(cfg),
        expected_grid_bounds=(cfg["model"]["bev_x_bound"], cfg["model"]["bev_y_bound"]),
    )
    batch_size = cfg["training"]["batch_size"]
    loader = DataLoader(
        Subset(dataset, range(batch_size)), batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_fn, pin_memory=True,
    )
    batch = next(iter(loader))
    sample_tokens = list(batch["sample_tokens"])
    try:
        model = BEVOcc(cfg).to(device).train()
        criterion = MultiScaleLoss(
            x_bound=tuple(cfg["model"]["bev_x_bound"]),
            y_bound=tuple(cfg["model"]["bev_y_bound"]),
            alpha=cfg["training"]["distance_weight_alpha"],
            pos_weight=cfg["training"]["bce_pos_weight"],
            scale_weights=tuple(cfg["training"]["deep_supervision_weights"]),
        )
        model_input = {
            key: batch[key].to(device, non_blocking=True)
            for key in ("images", "intrinsics", "extrinsics", "ego_motion")
        }
        target = batch["bev_gt"].unsqueeze(1).to(device, non_blocking=True)
        valid = batch["bev_valid_mask"].unsqueeze(1).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            output = model(model_input)
            loss, _ = criterion(output["predictions"], target, valid)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite smoke-test loss: {loss.item()}")
        loss.backward()
        torch.cuda.synchronize(device)
    except torch.OutOfMemoryError as exc:
        print(json.dumps(memory_report(device), indent=2))
        print(torch.cuda.memory_summary(device))
        raise RuntimeError(
            "Real-data GPU smoke test ran out of memory. Do not launch full training or "
            "claim GPU compatibility; use the documented low-memory decision path."
        ) from exc

    report = {
        "status": "pass",
        "config": str(Path(args.config).resolve()),
        "sample_tokens": sample_tokens,
        "batch_size": batch_size,
        "image_shape": list(batch["images"].shape),
        "prediction_shapes": [list(value.shape) for value in output["predictions"]],
        "loss": float(loss.detach().cpu()),
        "valid_cells": int(valid.sum().item()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(device),
        "memory": memory_report(device),
    }
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
