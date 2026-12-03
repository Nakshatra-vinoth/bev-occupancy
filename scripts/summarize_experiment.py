#!/usr/bin/env python3
"""Create machine-readable and static-figure summaries from a training history."""

import argparse
import json
from pathlib import Path


def summarize(history):
    if not history:
        raise ValueError("Training history is empty.")
    best = max(history, key=lambda row: row["val_metrics"]["occupancy_iou"])
    first, last = history[0], history[-1]
    return {
        "epochs_recorded": len(history),
        "first_epoch": first["epoch"],
        "last_epoch": last["epoch"],
        "initial_train_loss": first["train_loss"],
        "final_train_loss": last["train_loss"],
        "train_loss_reduction_fraction": (
            (first["train_loss"] - last["train_loss"]) / first["train_loss"]
        ),
        "initial_val_loss": first["val_loss"],
        "final_val_loss": last["val_loss"],
        "best_val_iou": best["val_metrics"]["occupancy_iou"],
        "best_val_iou_epoch": best["epoch"],
        "final_val_metrics": last["val_metrics"],
        "total_epoch_wall_seconds": sum(row["elapsed_seconds"] for row in history),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir")
    args = parser.parse_args()
    root = Path(args.experiment_dir)
    history = json.loads((root / "history.json").read_text(encoding="utf-8"))
    result = summarize(history)
    (root / "training_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Training-curve plotting requires matplotlib.") from exc

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(xlabel="epoch", ylabel="masked loss", title="Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(
        epochs, [row["train_metrics"]["occupancy_iou"] for row in history], label="train"
    )
    axes[1].plot(
        epochs, [row["val_metrics"]["occupancy_iou"] for row in history],
        label="validation",
    )
    axes[1].set(xlabel="epoch", ylabel="valid-cell IoU", title="Occupancy IoU")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "training_curves.png", dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
