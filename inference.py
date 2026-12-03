#!/usr/bin/env python3
# inference.py
"""
Inference and visualization for BEV-Occ model.

Generates BEV occupancy predictions and creates visualizations
showing camera images alongside the predicted occupancy grid.

Usage:
    python inference.py --config configs/bevocc_efficientb4.py \
                        --checkpoint checkpoints/best.pth \
                        --sample-token <token>
    
    # Visualize random samples
    python inference.py --config configs/bevocc_efficientb4.py \
                        --checkpoint checkpoints/best.pth \
                        --num-samples 10 --output-dir vis/
"""

import argparse
import logging
import os
import numpy as np
import torch

matplotlib = None
plt = None
LinearSegmentedColormap = None


def _load_matplotlib():
    """Load the optional plotting stack only for visualization execution."""
    global matplotlib, plt, LinearSegmentedColormap
    try:
        import matplotlib as _matplotlib
        _matplotlib.use("Agg")
        import matplotlib.pyplot as _plt
        from matplotlib.colors import LinearSegmentedColormap as _colormap
    except ImportError as exc:
        raise RuntimeError(
            "Visualization requires matplotlib. Install the nuScenes/visualization "
            "dependencies with 'python -m pip install -r requirements/nuscenes.txt'."
        ) from exc
    matplotlib, plt, LinearSegmentedColormap = _matplotlib, _plt, _colormap

from bevocc.config import bev_grid_shape, load_config
from bevocc.data import validate_nuscenes_layout
from bevocc.geometry import BEVGrid
from bevocc.logging_utils import configure_logging
from bevocc.models import BEVOcc

LOGGER = logging.getLogger("bevocc.inference")


def ego_grid_position(x_bound, y_bound):
    """Return plotting coordinates ``(column_x, row_y)`` for the ego origin."""
    grid = BEVGrid(tuple(x_bound), tuple(y_bound))
    column_x = (0.0 - grid.x_bound[0]) / grid.x_bound[2] - 0.5
    row_y = (0.0 - grid.y_bound[0]) / grid.y_bound[2] - 0.5
    return column_x, row_y


def visualize_bev(pred_prob, gt=None, save_path=None, title="BEV Occupancy",
                  x_bound=(-50.0, 50.0, 0.5), y_bound=(-50.0, 50.0, 0.5)):
    """
    Visualize BEV occupancy prediction as a heatmap.
    
    Args:
        pred_prob: (H, W) numpy array, occupancy probability [0, 1]
        gt: (H, W) numpy array, ground truth binary (optional)
        save_path: path to save figure
        title: plot title
    """
    fig, axes = plt.subplots(1, 2 if gt is not None else 1, figsize=(12, 6))
    if gt is None:
        axes = [axes]

    # Custom colormap: blue (free) → yellow → red (occupied)
    colors = ["#1a1a2e", "#16213e", "#0f3460", "#e94560", "#ff6b6b"]
    cmap = LinearSegmentedColormap.from_list("occ", colors)
    cmap.set_bad(color="#555555")  # UNKNOWN / unobserved target cells.

    # Prediction
    ax = axes[0]
    im = ax.imshow(pred_prob, cmap=cmap, vmin=0, vmax=1, origin="lower")
    ax.set_title(f"{title} - Prediction")
    ax.set_xlabel("X (grid cells)")
    ax.set_ylabel("Y (grid cells)")

    # Add ego vehicle marker at center
    cx, cy = ego_grid_position(x_bound, y_bound)
    ax.plot(cx, cy, "w^", markersize=10, label="Ego")
    ax.legend(loc="upper right")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Ground truth
    if gt is not None:
        ax = axes[1]
        im = ax.imshow(gt, cmap=cmap, vmin=0, vmax=1, origin="lower")
        ax.set_title(f"{title} - Ground Truth")
        ax.set_xlabel("X (grid cells)")
        ax.set_ylabel("Y (grid cells)")
        ax.plot(cx, cy, "w^", markersize=10, label="Ego")
        ax.legend(loc="upper right")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()


def visualize_full(images, pred_prob, gt=None, save_path=None, camera_names=None,
                   threshold=0.5,
                   x_bound=(-50.0, 50.0, 0.5), y_bound=(-50.0, 50.0, 0.5)):
    """
    Full visualization: camera images + BEV prediction + GT.
    
    Args:
        images: list of (H, W, 3) numpy arrays (camera images, unnormalized)
        pred_prob: (H, W) BEV prediction
        gt: (H, W) BEV ground truth
        save_path: path to save
    """
    n_cams = len(images)

    fig = plt.figure(figsize=(20, 12))

    # Top row: camera images (3 front cameras)
    for i in range(min(3, n_cams)):
        ax = fig.add_subplot(3, 3, i + 1)
        ax.imshow(images[i])
        name = camera_names[i] if camera_names else f"Camera {i}"
        ax.set_title(name, fontsize=10)
        ax.axis("off")

    # Middle row: camera images (3 back cameras)
    for i in range(3, min(6, n_cams)):
        ax = fig.add_subplot(3, 3, i + 1)
        ax.imshow(images[i])
        name = camera_names[i] if camera_names else f"Camera {i}"
        ax.set_title(name, fontsize=10)
        ax.axis("off")

    # Bottom row: BEV prediction and GT
    colors = ["#1a1a2e", "#16213e", "#0f3460", "#e94560", "#ff6b6b"]
    cmap = LinearSegmentedColormap.from_list("occ", colors)
    cmap.set_bad(color="#555555")

    extent = [x_bound[0], x_bound[1], y_bound[0], y_bound[1]]
    ax = fig.add_subplot(3, 3, 7)
    ax.imshow(pred_prob, cmap=cmap, vmin=0, vmax=1, origin="lower", extent=extent)
    ax.set_title("Predicted occupied probability", fontsize=10)
    ax.plot(0, 0, "w^", markersize=8)
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")

    if gt is not None:
        ax = fig.add_subplot(3, 3, 8)
        ax.imshow(gt, cmap=cmap, vmin=0, vmax=1, origin="lower", extent=extent)
        ax.set_title("GT: FREE / OCCUPIED / UNKNOWN (gray)", fontsize=10)
        ax.plot(0, 0, "w^", markersize=8)
        ax.set_xlabel("x forward (m)")
        ax.set_ylabel("y left (m)")

        # Thresholded output is shown separately from the calibrated probability.
        ax = fig.add_subplot(3, 3, 9)
        ax.imshow(pred_prob > threshold, cmap=cmap, vmin=0, vmax=1,
                  origin="lower", extent=extent)
        ax.set_title(f"Thresholded prediction (p > {threshold:g})", fontsize=10)
        ax.plot(0, 0, "w^", markersize=8)
        ax.set_xlabel("x forward (m)")
        ax.set_ylabel("y left (m)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sample-token", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="vis")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-tokens", choices=("train", "val"), default=None,
        help="Select samples from the token provenance stored in the checkpoint.",
    )
    parser.add_argument(
        "--temporal-history", type=int, default=8,
        help="Maximum contiguous keyframes replayed before a temporal target.",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    _load_matplotlib()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    validate_nuscenes_layout(data_cfg["dataroot"], data_cfg["version"])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Build model
    model = BEVOcc(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Build dataset
    from nuscenes.nuscenes import NuScenes
    from bevocc.data import NuScenesBEVDataset

    nusc = NuScenes(version=data_cfg["version"], dataroot=data_cfg["dataroot"], verbose=True)
    val_dataset = NuScenesBEVDataset(
        nusc, split=data_cfg[f"{args.split}_split"], config=data_cfg,
        expected_bev_shape=bev_grid_shape(cfg),
        expected_grid_bounds=(cfg["model"]["bev_x_bound"], cfg["model"]["bev_y_bound"]),
    )

    # Select samples
    if args.sample_token:
        indices = [i for i, t in enumerate(val_dataset.samples)
                   if t == args.sample_token]
        if not indices:
            raise ValueError(
                f"Sample token {args.sample_token!r} is not present in the configured validation split."
            )
    elif args.checkpoint_tokens:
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
        indices = [token_to_index[token] for token in desired[:args.num_samples]]
    else:
        import random
        indices = random.Random(args.seed).sample(
            range(len(val_dataset)), min(args.num_samples, len(val_dataset))
        )

    camera_names = list(val_dataset.cameras)
    token_to_index = {token: i for i, token in enumerate(val_dataset.samples)}

    print(f"Visualizing {len(indices)} samples...")
    for idx in indices:
        context_indices = [idx]
        if model.use_temporal:
            if args.temporal_history <= 0:
                raise ValueError("--temporal-history must be positive.")
            context_indices = []
            token_cursor = val_dataset.samples[idx]
            while token_cursor and len(context_indices) < args.temporal_history:
                context_idx = token_to_index.get(token_cursor)
                if context_idx is None:
                    break
                context_indices.append(context_idx)
                token_cursor = nusc.get("sample", token_cursor)["prev"]
            context_indices.reverse()

        hidden = None
        sample = None
        output = None
        for context_idx in context_indices:
            sample = val_dataset[context_idx]
            batch = {
                "images": sample["images"].unsqueeze(0).to(device),
                "intrinsics": sample["intrinsics"].unsqueeze(0).to(device),
                "extrinsics": sample["extrinsics"].unsqueeze(0).to(device),
                "ego_motion": sample["ego_motion"].unsqueeze(0).to(device),
            }
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                output = model(batch, prev_hidden=hidden)
            hidden = output["hidden"]

        token = sample["sample_token"]

        pred_prob = torch.sigmoid(output["predictions"][0]).squeeze().cpu().numpy()
        gt = np.where(
            sample["bev_valid_mask"].numpy().astype(bool),
            sample["bev_gt"].numpy(),
            np.nan,
        )

        # Unnormalize images for display
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        imgs = []
        for i in range(sample["images"].shape[0]):
            img = sample["images"][i].permute(1, 2, 0).numpy()
            img = img * std + mean
            img = np.clip(img, 0, 1)
            imgs.append(img)

        # Visualize
        save_path = os.path.join(args.output_dir, f"{token[:8]}_full.png")
        x_bound = tuple(cfg["model"]["bev_x_bound"])
        y_bound = tuple(cfg["model"]["bev_y_bound"])
        visualize_full(
            imgs, pred_prob, gt, save_path, camera_names, threshold=args.threshold,
            x_bound=x_bound, y_bound=y_bound,
        )

        save_path = os.path.join(args.output_dir, f"{token[:8]}_bev.png")
        visualize_bev(pred_prob, gt, save_path, x_bound=x_bound, y_bound=y_bound)

    print(f"Done! Visualizations saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
