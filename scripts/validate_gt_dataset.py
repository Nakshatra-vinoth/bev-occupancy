#!/usr/bin/env python3
"""Strictly validate coverage and metadata for a nuScenes occupancy target set."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bevocc.occupancy import SCHEMA_VERSION, load_occupancy_target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    gt_dir = Path(args.gt_dir).resolve()
    expected_tokens = [sample["token"] for sample in nusc.sample]
    expected_set = set(expected_tokens)
    actual_paths = sorted(gt_dir.glob("*.npz"))
    actual_set = {path.stem for path in actual_paths}
    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)

    totals = {
        "input_points": 0, "rays_used": 0, "points_rejected": 0,
        "free_cells": 0, "occupied_cells": 0, "unknown_cells": 0,
        "ground_points": 0,
    }
    failures = []
    sample_statistics = []
    for token in expected_tokens:
        path = gt_dir / f"{token}.npz"
        if not path.is_file():
            continue
        try:
            target = load_occupancy_target(path, expected_token=token)
            if target.metadata["schema_version"] != SCHEMA_VERSION:
                raise ValueError("schema mismatch")
            if target.metadata["num_sweeps"] != 1:
                raise ValueError("target is not single-sweep")
            if target.occupancy.shape != (200, 200):
                raise ValueError(f"unexpected shape {target.occupancy.shape}")
            stats = target.statistics
            for key in totals:
                if key == "ground_points":
                    totals[key] += stats["ground_filter"]["ground_points"]
                else:
                    totals[key] += stats[key]
            sample_statistics.append({
                "token": token,
                "free_percent": stats["free_percent"],
                "occupied_percent": stats["occupied_percent"],
                "unknown_percent": stats["unknown_percent"],
                "ground_points": stats["ground_filter"]["ground_points"],
                "plane_normal_z": stats["ground_filter"]["plane_normal"][2],
            })
        except Exception as exc:
            failures.append({"token": token, "error": str(exc)})

    valid_count = len(sample_statistics)
    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "dataset_version": args.version,
        "expected_targets": len(expected_tokens),
        "actual_targets": len(actual_paths),
        "valid_targets": valid_count,
        "missing_tokens": missing,
        "unexpected_tokens": unexpected,
        "validation_failures": failures,
        "totals": totals,
        "statistics": {},
    }
    for key in ("free_percent", "occupied_percent", "unknown_percent", "ground_points"):
        values = np.array([sample[key] for sample in sample_statistics], dtype=np.float64)
        report["statistics"][key] = {
            "mean": float(values.mean()) if len(values) else None,
            "min": float(values.min()) if len(values) else None,
            "max": float(values.max()) if len(values) else None,
        }
    normal_z = np.array(
        [sample["plane_normal_z"] for sample in sample_statistics], dtype=np.float64
    )
    tilts = np.degrees(np.arccos(np.clip(normal_z, -1.0, 1.0)))
    report["statistics"]["ground_plane_tilt_degrees"] = {
        "mean": float(tilts.mean()) if len(tilts) else None,
        "min": float(tilts.min()) if len(tilts) else None,
        "max": float(tilts.max()) if len(tilts) else None,
    }
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "totals"}, indent=2))
    if missing or unexpected or failures or valid_count != len(expected_tokens):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
