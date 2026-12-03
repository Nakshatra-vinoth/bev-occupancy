#!/usr/bin/env python3
"""Machine-check the required artifacts for the Phase 3 mini GPU gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--gt-report", required=True)
    parser.add_argument("--gpu-smoke-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.experiment_dir).resolve()
    failures = []

    def load_json(path, label):
        path = Path(path)
        if not path.is_file():
            failures.append(f"missing {label}: {path}")
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    config = load_json(root / "config_snapshot.json", "config snapshot")
    history = load_json(root / "history.json", "training history")
    evaluation = load_json(root / "evaluation.json", "evaluation results")
    reproducibility = load_json(root / "reproducibility.json", "reproducibility manifest")
    gt = load_json(args.gt_report, "GT validation report")
    gpu_smoke = load_json(args.gpu_smoke_report, "GPU smoke report")

    expected_epochs = config.get("training", {}).get("epochs")
    if expected_epochs != 24:
        failures.append(f"expected 24 configured epochs, got {expected_epochs}")
    if not isinstance(history, list) or len(history) != expected_epochs:
        failures.append(f"history contains {len(history) if isinstance(history, list) else 0} epochs")
    elif history[-1].get("epoch") != expected_epochs - 1:
        failures.append(f"last history epoch is {history[-1].get('epoch')}")

    checkpoint_path = root / "checkpoints" / "best.pth"
    checkpoint_summary = {}
    if not checkpoint_path.is_file():
        failures.append(f"missing best checkpoint: {checkpoint_path}")
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_summary = {
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
            "train_tokens": len(checkpoint.get("train_tokens", [])),
            "val_tokens": len(checkpoint.get("val_tokens", [])),
            "best_iou": checkpoint.get("best_iou"),
        }
        if checkpoint_summary["train_tokens"] != 323:
            failures.append(f"checkpoint train token count={checkpoint_summary['train_tokens']}")
        if checkpoint_summary["val_tokens"] != 81:
            failures.append(f"checkpoint val token count={checkpoint_summary['val_tokens']}")

    required_metrics = (
        "occupancy_iou", "precision", "recall", "accuracy",
        "distance_weighted_error", "occupied_fraction", "free_fraction",
    )
    if evaluation.get("n_samples") != 81 or evaluation.get("split") != "val":
        failures.append(
            f"evaluation is not the complete mini-val split: "
            f"n={evaluation.get('n_samples')} split={evaluation.get('split')}"
        )
    for key in required_metrics:
        value = evaluation.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"evaluation metric {key} is missing or non-finite")

    if not reproducibility.get("hardware", {}).get("cuda_available"):
        failures.append("training reproducibility manifest does not record CUDA")
    if gpu_smoke.get("status") != "pass":
        failures.append("real-data GPU smoke test did not pass")
    if not (
        gt.get("expected_targets") == gt.get("actual_targets")
        == gt.get("valid_targets") == 404
    ) or gt.get("missing_tokens") or gt.get("validation_failures"):
        failures.append("GT validation is incomplete")
    qualitative = sorted((root / "qualitative").glob("*_full.png"))
    if not qualitative:
        failures.append("no qualitative full-view PNGs were generated")

    report = {
        "status": "pass" if not failures else "fail",
        "experiment_dir": str(root),
        "checkpoint": checkpoint_summary,
        "evaluation_samples": evaluation.get("n_samples"),
        "qualitative_full_views": len(qualitative),
        "failures": failures,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
