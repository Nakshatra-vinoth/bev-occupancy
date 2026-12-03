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
import json
import logging
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from bevocc.config import bev_grid_shape, load_config
from bevocc.data import validate_nuscenes_layout
from bevocc.logging_utils import configure_logging
from bevocc.experiment import (
    capture_rng_state,
    deterministic_subset_indices,
    restore_rng_state,
    seed_everything,
    write_reproducibility_bundle,
)
from bevocc.models import BEVOcc, TemporalSequenceState
from bevocc.losses import MultiScaleLoss
from bevocc.metrics import OccupancyMetrics

LOGGER = logging.getLogger("bevocc.train")


def freeze_batch_norm_statistics(module):
    """Use fixed BatchNorm statistics while leaving affine weights trainable."""
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


def log_cuda_memory(prefix):
    """Log current and peak CUDA allocator state in MiB."""
    if not torch.cuda.is_available():
        return
    device = torch.cuda.current_device()
    mib = 1024 ** 2
    properties = torch.cuda.get_device_properties(device)
    LOGGER.info(
        "%s CUDA memory: allocated=%.1f MiB reserved=%.1f MiB "
        "peak_allocated=%.1f MiB peak_reserved=%.1f MiB total=%.1f MiB",
        prefix,
        torch.cuda.memory_allocated(device) / mib,
        torch.cuda.memory_reserved(device) / mib,
        torch.cuda.max_memory_allocated(device) / mib,
        torch.cuda.max_memory_reserved(device) / mib,
        properties.total_memory / mib,
    )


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
        {"params": backbone_params, "lr": cfg["lr"] * cfg["backbone_lr_multiplier"]},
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
                    scaler, device, epoch, cfg, model_cfg, writer=None,
                    global_step=0):
    """Train for one epoch."""
    model.train()
    if cfg.get("freeze_batch_norm", False):
        model.apply(freeze_batch_norm_statistics)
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
            global_step += 1

        # Track metrics
        total_loss += loss_dict["total_loss"]
        num_batches += 1

        with torch.no_grad():
            pred_prob = torch.sigmoid(output["predictions"][0].squeeze(1))
            metrics.update(pred_prob, bev_gt, bev_valid_mask)

        # Logging
        if batch_idx % 50 == 0:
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
        global_step += 1

    avg_loss = total_loss / max(num_batches, 1)
    results = metrics.compute()

    return avg_loss, results, global_step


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
    parser.add_argument("--experiment-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--overfit", action="store_true",
                        help="Validate on the exact deterministic training subset.")
    parser.add_argument("--max-run-epochs", type=int, default=None,
                        help="Limit epochs executed by this invocation; useful for resume tests.")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    if args.cpu_threads <= 0:
        raise ValueError("--cpu-threads must be positive.")
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)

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
    experiment_dir = Path(
        args.experiment_dir or Path(train_cfg["checkpoint_dir"]).parent
    ).resolve()
    checkpoint_dir = experiment_dir / "checkpoints"
    train_cfg["checkpoint_dir"] = str(checkpoint_dir)
    validate_nuscenes_layout(data_cfg["dataroot"], data_cfg["version"])

    # Device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Using device: %s", device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        LOGGER.info(
            "CUDA device=%s torch_cuda=%s cuDNN=%s",
            torch.cuda.get_device_name(device), torch.version.cuda,
            torch.backends.cudnn.version(),
        )
        log_cuda_memory("startup")

    # Build model
    try:
        model = BEVOcc(cfg).to(device)
    except torch.OutOfMemoryError as exc:
        log_cuda_memory("OOM while constructing model")
        raise RuntimeError(
            "CUDA out of memory while constructing the Phase 3 model; do not launch training."
        ) from exc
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

    train_indices = deterministic_subset_indices(len(train_dataset), args.train_limit, args.seed)
    train_tokens = [train_dataset.samples[index] for index in train_indices]
    train_dataset_view = Subset(train_dataset, train_indices)
    if args.overfit:
        val_dataset_view = train_dataset_view
        val_tokens = list(train_tokens)
    else:
        val_indices = deterministic_subset_indices(
            len(val_dataset), args.val_limit, args.seed + 1
        )
        val_tokens = [val_dataset.samples[index] for index in val_indices]
        val_dataset_view = Subset(val_dataset, val_indices)

    data_generator = torch.Generator().manual_seed(args.seed)
    write_reproducibility_bundle(
        experiment_dir, config=cfg, seed=args.seed,
        train_tokens=train_tokens, val_tokens=val_tokens,
        command=[sys.executable, *sys.argv],
    )
    LOGGER.info(
        "Experiment directory=%s train_samples=%d val_samples=%d seed=%d",
        experiment_dir, len(train_tokens), len(val_tokens), args.seed,
    )

    train_loader = DataLoader(
        train_dataset_view, batch_size=train_cfg["batch_size"],
        shuffle=not model.use_temporal, num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn, pin_memory=device.type == "cuda", drop_last=True,
        generator=data_generator,
    )
    if len(train_loader) == 0:
        raise ValueError(
            "Training subset is smaller than training.batch_size while drop_last=True. "
            "Reduce batch_size or increase --train-limit."
        )
    val_loader = DataLoader(
        val_dataset_view, batch_size=train_cfg["batch_size"],
        shuffle=False, num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn, pin_memory=device.type == "cuda",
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
    writer = SummaryWriter(str(experiment_dir / "tensorboard"))

    # Resume
    start_epoch = 0
    best_iou = 0.0
    global_step = 0
    resume_validation = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt.get("train_tokens") != train_tokens or ckpt.get("val_tokens") != val_tokens:
            raise ValueError("Resume checkpoint subset tokens do not match this invocation.")
        if ckpt.get("config") != cfg:
            raise ValueError("Resume checkpoint configuration does not match this invocation.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_iou = ckpt.get("best_iou", 0.0)
        global_step = ckpt.get("global_step", 0)
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            LOGGER.warning("Resume checkpoint has no scheduler state; LR continuity is unverified.")
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        else:
            LOGGER.warning("Resume checkpoint has no AMP scaler state.")
        if "rng_state" in ckpt:
            restore_rng_state(ckpt["rng_state"], data_generator)
        resume_validation = {
            "checkpoint": str(Path(args.resume).resolve()),
            "loaded_epoch": int(ckpt["epoch"]),
            "start_epoch": int(start_epoch),
            "global_step": int(global_step),
            "optimizer_state_entries": len(optimizer.state),
            "scheduler_last_epoch": int(scheduler.last_epoch),
            "scaler_state": scaler.state_dict(),
        }
        (experiment_dir / "resume_validation.json").write_text(
            json.dumps(resume_validation, indent=2) + "\n", encoding="utf-8"
        )
        LOGGER.info("Resumed from epoch %d, best IoU %.4f", start_epoch, best_iou)

    # Checkpoint dir
    os.makedirs(train_cfg["checkpoint_dir"], exist_ok=True)
    history_path = experiment_dir / "history.json"
    if args.resume and history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        history = []

    # Training loop
    LOGGER.info("Starting training for %d epochs", train_cfg["epochs"])
    end_epoch = train_cfg["epochs"]
    if args.max_run_epochs is not None:
        if args.max_run_epochs <= 0:
            raise ValueError("--max-run-epochs must be positive.")
        end_epoch = min(end_epoch, start_epoch + args.max_run_epochs)
    for epoch in range(start_epoch, end_epoch):
        t0 = time.time()

        # Train
        try:
            train_loss, train_metrics, global_step = train_one_epoch(
                model, train_loader, criterion, optimizer, scheduler,
                scaler, device, epoch, train_cfg, model_cfg, writer,
                global_step=global_step,
            )
        except torch.OutOfMemoryError as exc:
            log_cuda_memory(f"OOM at epoch {epoch}")
            if device.type == "cuda":
                LOGGER.error("CUDA allocator summary:\n%s", torch.cuda.memory_summary(device))
            raise RuntimeError(
                "CUDA out of memory during Phase 3 training. Do not report this run as "
                "GPU-compatible. Record the allocator report before considering the "
                "documented low-memory configuration."
            ) from exc

        # Validate
        try:
            val_loss, val_metrics = validate(
                model, val_loader, criterion, device, train_cfg, model_cfg
            )
        except torch.OutOfMemoryError as exc:
            log_cuda_memory(f"validation OOM at epoch {epoch}")
            if device.type == "cuda":
                LOGGER.error("CUDA allocator summary:\n%s", torch.cuda.memory_summary(device))
            raise RuntimeError(
                "CUDA out of memory during Phase 3 validation; do not report the run as complete."
            ) from exc

        elapsed = time.time() - t0
        log_cuda_memory(f"epoch {epoch}")
        epoch_record = {
            "epoch": epoch,
            "global_step": global_step,
            "elapsed_seconds": elapsed,
            "train_loss": train_loss,
            "train_metrics": train_metrics,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        }
        history.append(epoch_record)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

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
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
            "global_step": global_step,
            "rng_state": capture_rng_state(data_generator),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }

        if (epoch + 1) % train_cfg["save_every"] == 0:
            torch.save(ckpt, os.path.join(train_cfg["checkpoint_dir"], f"epoch_{epoch}.pth"))
        torch.save(ckpt, os.path.join(train_cfg["checkpoint_dir"], "latest.pth"))
        if is_best:
            torch.save(ckpt, os.path.join(train_cfg["checkpoint_dir"], "best.pth"))
            LOGGER.info("New best IoU: %.4f", best_iou)

    if end_epoch < train_cfg["epochs"]:
        LOGGER.info(
            "Invocation stopped after epoch %d by --max-run-epochs; configured training "
            "continues through epoch %d. Best validation IoU so far: %.4f",
            end_epoch - 1, train_cfg["epochs"] - 1, best_iou,
        )
    else:
        LOGGER.info("Training complete. Best validation IoU: %.4f", best_iou)
    writer.close()


if __name__ == "__main__":
    main()
