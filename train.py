#!/usr/bin/env python3
# train.py
"""
Training script for BEV-Occ model.

Features:
- Mixed precision (AMP) training
- Gradient accumulation
- Cosine LR schedule with warmup
- Multi-scale deep supervision loss
- Distance-weighted BCE loss
- TensorBoard logging
- Checkpoint saving with best model tracking

Usage:
    python train.py --config configs/bevocc_efficientb4.py
    python train.py --config configs/bevocc_efficientb4.py --resume checkpoints/latest.pth
"""

import argparse
import logging
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bevocc.config import bev_grid_shape, load_config
from bevocc.data import validate_nuscenes_layout
from bevocc.logging_utils import configure_logging
from bevocc.models import BEVOcc, TemporalSequenceState
from bevocc.losses import MultiScaleLoss
from bevocc.metrics import OccupancyMetrics

LOGGER = logging.getLogger("bevocc.train")


def build_optimizer(model, cfg):
    """Build optimizer with separate LR for backbone."""
    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if "backbone" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": cfg["lr"] * 0.1},  # Lower LR for pretrained
        {"params": other_params, "lr": cfg["lr"]},
    ]

    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(param_groups, weight_decay=cfg["weight_decay"])
    else:
        return torch.optim.Adam(param_groups, weight_decay=cfg["weight_decay"])


def build_scheduler(optimizer, cfg, steps_per_epoch):
    """Build cosine LR scheduler with warmup."""
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        else:
            import math
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(cfg["min_lr"] / cfg["lr"],
                       0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, dataloader, criterion, optimizer, scheduler,
                    scaler, device, epoch, cfg, model_cfg, writer=None):
    """Train for one epoch."""
    model.train()
    metrics = OccupancyMetrics(
        x_bound=tuple(model_cfg["bev_x_bound"]),
        y_bound=tuple(model_cfg["bev_y_bound"]),
    )

    accum_steps = cfg["accumulation_steps"]
    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad()
    sequence_state = TemporalSequenceState()

    for batch_idx, batch in enumerate(dataloader):
        # Move to device
        images = batch["images"].to(device)
        intrinsics = batch["intrinsics"].to(device)
        extrinsics = batch["extrinsics"].to(device)
        bev_gt = batch["bev_gt"].to(device)
        bev_valid_mask = batch["bev_valid_mask"].to(device)
        ego_motion = batch["ego_motion"].to(device)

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

        # Forward pass with mixed precision
        amp_enabled = cfg.get("use_amp", True) and device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            output = model(model_input, prev_hidden=prev_hidden)
            
            # Target shape: (B, 1, H, W)
            target = bev_gt.unsqueeze(1)
            valid_mask = bev_valid_mask.unsqueeze(1)
            loss, loss_dict = criterion(output["predictions"], target, valid_mask)
            loss = loss / accum_steps

        # Backward
        scaler.scale(loss).backward()
        if model.use_temporal:
            sequence_state.update(output["hidden"])

        # Gradient accumulation
        if (batch_idx + 1) % accum_steps == 0:
            if cfg.get("grad_clip", 0) > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        # Track metrics
        total_loss += loss_dict["total_loss"]
        num_batches += 1

        with torch.no_grad():
            pred_prob = torch.sigmoid(output["predictions"][0].squeeze(1))
            metrics.update(pred_prob, bev_gt, bev_valid_mask)

        # Logging
        if batch_idx % 50 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            lr = optimizer.param_groups[1]["lr"]
            LOGGER.info(
                "Epoch %d [%d/%d] loss=%.4f lr=%.6g",
                epoch, batch_idx, len(dataloader), loss_dict["total_loss"], lr,
            )

            if writer:
                writer.add_scalar("train/loss", loss_dict["total_loss"], global_step)
                writer.add_scalar("train/lr", lr, global_step)
                for k, v in loss_dict.items():
                    writer.add_scalar(f"train/{k}", v, global_step)

    # Do not discard the final partial accumulation window.
    if num_batches and num_batches % accum_steps:
        remainder = num_batches % accum_steps
        scaler.unscale_(optimizer)
        correction = accum_steps / remainder
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(correction)
        if cfg.get("grad_clip", 0) > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        scheduler.step()

    avg_loss = total_loss / max(num_batches, 1)
    results = metrics.compute()

    return avg_loss, results


@torch.no_grad()
def validate(model, dataloader, criterion, device, cfg, model_cfg):
    """Validate the model."""
    model.eval()
    metrics = OccupancyMetrics(
        x_bound=tuple(model_cfg["bev_x_bound"]),
        y_bound=tuple(model_cfg["bev_y_bound"]),
    )
    total_loss = 0.0
    num_batches = 0
    sequence_state = TemporalSequenceState()

    for batch in dataloader:
        images = batch["images"].to(device)
        intrinsics = batch["intrinsics"].to(device)
        extrinsics = batch["extrinsics"].to(device)
        bev_gt = batch["bev_gt"].to(device)
        bev_valid_mask = batch["bev_valid_mask"].to(device)
        ego_motion = batch["ego_motion"].to(device)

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

        amp_enabled = cfg.get("use_amp", True) and device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            output = model(model_input, prev_hidden=prev_hidden)
            target = bev_gt.unsqueeze(1)
            valid_mask = bev_valid_mask.unsqueeze(1)
            loss, loss_dict = criterion(output["predictions"], target, valid_mask)
        if model.use_temporal:
            sequence_state.update(output["hidden"])

        total_loss += loss_dict["total_loss"]
        num_batches += 1

        pred_prob = torch.sigmoid(output["predictions"][0].squeeze(1))
        metrics.update(pred_prob, bev_gt, bev_valid_mask)

    avg_loss = total_loss / max(num_batches, 1)
    results = metrics.compute()

    return avg_loss, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError(
            "Training requires TensorBoard. Install it inside the active environment with "
            "'python -m pip install -r requirements/training.txt'."
        ) from exc

    # Load config
    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    validate_nuscenes_layout(data_cfg["dataroot"], data_cfg["version"])

    # Device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Using device: %s", device)

    # Build model
    model = BEVOcc(cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info("Model parameters: %.1fM", num_params / 1e6)

    # Build dataset & dataloader
    from nuscenes.nuscenes import NuScenes
    from bevocc.data import NuScenesBEVDataset, collate_fn

    nusc = NuScenes(version=data_cfg["version"], dataroot=data_cfg["dataroot"], verbose=True)

    expected_shape = bev_grid_shape(cfg)
    train_dataset = NuScenesBEVDataset(
        nusc, split=data_cfg["train_split"], config=data_cfg,
        expected_bev_shape=expected_shape,
        expected_grid_bounds=(model_cfg["bev_x_bound"], model_cfg["bev_y_bound"]),
    )
    val_dataset = NuScenesBEVDataset(
        nusc, split=data_cfg["val_split"], config=data_cfg,
        expected_bev_shape=expected_shape,
        expected_grid_bounds=(model_cfg["bev_x_bound"], model_cfg["bev_y_bound"]),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg["batch_size"],
        shuffle=not model.use_temporal, num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg["batch_size"],
        shuffle=False, num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn, pin_memory=True,
    )

    # Loss
    criterion = MultiScaleLoss(
        x_bound=tuple(model_cfg["bev_x_bound"]),
        y_bound=tuple(model_cfg["bev_y_bound"]),
        alpha=train_cfg["distance_weight_alpha"],
        pos_weight=train_cfg["bce_pos_weight"],
        scale_weights=tuple(train_cfg["deep_supervision_weights"]),
    )

    # Optimizer & scheduler
    optimizer = build_optimizer(model, train_cfg)
    import math
    steps_per_epoch = math.ceil(len(train_loader) / train_cfg["accumulation_steps"])
    scheduler = build_scheduler(optimizer, train_cfg, steps_per_epoch)

    # Mixed precision scaler
    scaler = torch.amp.GradScaler(
        "cuda", enabled=train_cfg.get("use_amp", True) and device.type == "cuda"
    )

    # TensorBoard
    writer = SummaryWriter("runs/bevocc")

    # Resume
    start_epoch = 0
    best_iou = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_iou = ckpt.get("best_iou", 0.0)
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            LOGGER.warning("Resume checkpoint has no scheduler state; LR continuity is unverified.")
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        else:
            LOGGER.warning("Resume checkpoint has no AMP scaler state.")
        LOGGER.info("Resumed from epoch %d, best IoU %.4f", start_epoch, best_iou)

    # Checkpoint dir
    os.makedirs(train_cfg["checkpoint_dir"], exist_ok=True)

    # Training loop
    LOGGER.info("Starting training for %d epochs", train_cfg["epochs"])
    for epoch in range(start_epoch, train_cfg["epochs"]):
        t0 = time.time()

        # Train
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, device, epoch, train_cfg, model_cfg, writer
        )

        # Validate
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, train_cfg, model_cfg
        )

        elapsed = time.time() - t0

        # Log
        LOGGER.info(
            "Epoch %d (%.0fs) train_loss=%.4f train_iou=%.4f "
            "val_loss=%.4f val_iou=%.4f val_dwe=%.4f",
            epoch, elapsed, train_loss, train_metrics["occupancy_iou"],
            val_loss, val_metrics["occupancy_iou"], val_metrics["distance_weighted_error"],
        )

        if writer:
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/iou", val_metrics["occupancy_iou"], epoch)
            writer.add_scalar("val/dwe", val_metrics["distance_weighted_error"], epoch)

        # Save checkpoint
        is_best = val_metrics["occupancy_iou"] > best_iou
        if is_best:
            best_iou = val_metrics["occupancy_iou"]

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
            "best_iou": best_iou,
            "val_metrics": val_metrics,
        }

        if (epoch + 1) % train_cfg["save_every"] == 0:
            torch.save(ckpt, os.path.join(train_cfg["checkpoint_dir"], f"epoch_{epoch}.pth"))
        torch.save(ckpt, os.path.join(train_cfg["checkpoint_dir"], "latest.pth"))
        if is_best:
            torch.save(ckpt, os.path.join(train_cfg["checkpoint_dir"], "best.pth"))
            LOGGER.info("New best IoU: %.4f", best_iou)

    LOGGER.info("Training complete. Best validation IoU: %.4f", best_iou)
    writer.close()


if __name__ == "__main__":
    main()
