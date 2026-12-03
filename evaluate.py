#!/usr/bin/env python3
# evaluate.py
"""
Evaluation script for BEV-Occ model.

Computes:
- Occupancy IoU (global + per-distance-bin)
- Distance-weighted Error
- Precision / Recall
- Inference speed (FPS)

Usage:
    python evaluate.py --config configs/bevocc_efficientb4.py --checkpoint checkpoints/best.pth
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from bevocc.config import bev_grid_shape, load_config
from bevocc.data import validate_nuscenes_layout
from bevocc.logging_utils import configure_logging
from bevocc.models import BEVOcc, TemporalSequenceState
from bevocc.metrics import OccupancyMetrics

LOGGER = logging.getLogger("bevocc.evaluate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate the first N samples of the selected split.")
    parser.add_argument(
        "--checkpoint-tokens", choices=("train", "val"), default=None,
        help="Evaluate exactly the ordered token list stored in the checkpoint.",
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=str, default=None,
                        help="Optional JSON path for metrics and timing metadata.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    if args.cpu_threads <= 0:
        raise ValueError("--cpu-threads must be positive.")
    torch.set_num_threads(args.cpu_threads)

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    validate_nuscenes_layout(data_cfg["dataroot"], data_cfg["version"])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Build model
    model = BEVOcc(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    LOGGER.info("Loaded checkpoint from epoch %s", ckpt.get("epoch", "unknown"))
    if model.use_temporal and args.batch_size != 1:
        raise ValueError("Temporal evaluation requires --batch-size 1 to preserve sequence state.")

    # Build dataset
    from nuscenes.nuscenes import NuScenes
    from bevocc.data import NuScenesBEVDataset, collate_fn

    nusc = NuScenes(version=data_cfg["version"], dataroot=data_cfg["dataroot"], verbose=True)
    val_dataset = NuScenesBEVDataset(
        nusc, split=data_cfg[f"{args.split}_split"], config=data_cfg,
        expected_bev_shape=bev_grid_shape(cfg),
        expected_grid_bounds=(cfg["model"]["bev_x_bound"], cfg["model"]["bev_y_bound"]),
    )
    if args.checkpoint_tokens is not None:
        desired = ckpt.get(f"{args.checkpoint_tokens}_tokens")
        if not desired:
            raise ValueError(
                f"Checkpoint has no {args.checkpoint_tokens}_tokens provenance."
            )
        token_to_index = {token: index for index, token in enumerate(val_dataset.samples)}
        missing = [token for token in desired if token not in token_to_index]
        if missing:
            raise ValueError(
                f"{len(missing)} checkpoint tokens are absent from selected {args.split} split."
            )
        val_dataset = Subset(val_dataset, [token_to_index[token] for token in desired])
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive.")
        val_dataset = Subset(val_dataset, range(min(args.limit, len(val_dataset))))
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=cfg["training"]["num_workers"],
        collate_fn=collate_fn, pin_memory=device.type == "cuda",
    )

    # Metrics
    metrics = OccupancyMetrics(
        x_bound=tuple(cfg["model"]["bev_x_bound"]),
        y_bound=tuple(cfg["model"]["bev_y_bound"]),
        distance_bins=tuple(cfg["evaluation"]["distance_bins"]),
        threshold=(args.threshold if args.threshold is not None
                   else cfg["evaluation"]["iou_threshold"]),
    )

    # Evaluate
    total_time = 0.0
    frame_latencies = []
    num_frames = 0
    sequence_state = TemporalSequenceState()

    LOGGER.info("Running evaluation")
    with torch.no_grad():
        for batch in val_loader:
            images = batch["images"].to(device)
            intrinsics = batch["intrinsics"].to(device)
            extrinsics = batch["extrinsics"].to(device)
            ego_motion = batch["ego_motion"].to(device)
            bev_gt = batch["bev_gt"].to(device)
            bev_valid_mask = batch["bev_valid_mask"].to(device)

            model_input = {
                "images": images,
                "intrinsics": intrinsics,
                "extrinsics": extrinsics,
                "ego_motion": ego_motion,
            }
            prev_hidden = None
            if model.use_temporal:
                prev_hidden = sequence_state.previous(
                    batch["scene_tokens"], batch["is_first_frame"]
                )

            # Time inference
            torch.cuda.synchronize() if device.type == "cuda" else None
            t0 = time.time()

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                output = model(model_input, prev_hidden=prev_hidden)
            if model.use_temporal:
                sequence_state.update(output["hidden"])

            torch.cuda.synchronize() if device.type == "cuda" else None
            elapsed = time.time() - t0
            total_time += elapsed
            num_frames += images.shape[0]
            frame_latencies.extend([elapsed / images.shape[0]] * images.shape[0])

            # Compute metrics
            pred_prob = torch.sigmoid(output["predictions"][0].squeeze(1))
            metrics.update(pred_prob, bev_gt, bev_valid_mask)

    # Print results
    fps = num_frames / max(total_time, 1e-6)
    LOGGER.info(
        "Model-only throughput: %.1f FPS (%.1f ms/frame); excludes data loading and H2D transfer",
        fps, total_time / num_frames * 1000,
    )
    LOGGER.info("\n%s", metrics.summary())

    # Save results
    results = metrics.compute()
    results["fps"] = fps
    results["latency_ms_mean"] = total_time / max(num_frames, 1) * 1000
    results["latency_ms_median"] = float(np.median(frame_latencies) * 1000)
    results["latency_ms_p95"] = float(np.percentile(frame_latencies, 95) * 1000)
    results["timing_scope"] = "model_only_excluding_data_and_host_to_device"
    results["timing_method"] = (
        "wall-clock per forward batch; CUDA synchronized before and after; no warm-up excluded"
    )
    results["split"] = args.split
    results["checkpoint_tokens"] = args.checkpoint_tokens
    results["checkpoint"] = str(Path(args.checkpoint).resolve())
    results["device"] = str(device)
    if args.output:
        output_path = __import__("pathlib").Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Saved metrics to %s", output_path)
    else:
        LOGGER.info("No --output path supplied; metrics were not written to disk")


if __name__ == "__main__":
    main()
