#!/usr/bin/env python3
# scripts/generate_gt.py
"""
Generate observed BEV occupancy ground truth from nuScenes LiDAR rays.

Phase 2 emits binary occupancy, an explicit validity mask and a three-state
UNKNOWN/FREE/OCCUPIED grid. Generation defaults to one sweep. Multi-sweep
generation is rejected because ego-only aggregation would create dynamic trails.

Usage:
    python scripts/generate_gt.py --dataroot data/nuscenes --version v1.0-trainval
    python scripts/generate_gt.py --dataroot data/nuscenes --version v1.0-mini
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np

from bevocc.occupancy import (
    GroundFilterConfig,
    RaycastConfig,
    create_observed_occupancy,
    save_occupancy_target,
)
try:
    from tqdm import tqdm
    from pyquaternion import Quaternion
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud
except ImportError as exc:
    tqdm = Quaternion = NuScenes = LidarPointCloud = None
    _NUSCENES_IMPORT_ERROR = exc
else:
    _NUSCENES_IMPORT_ERROR = None


def get_transform(translation, rotation):
    """Create 4x4 transformation matrix."""
    T = np.eye(4)
    T[:3, :3] = Quaternion(rotation).rotation_matrix
    T[:3, 3] = translation
    return T


def load_keyframe_lidar(nusc, sample):
    """Load one keyframe sweep in reference ego coordinates and its ray origin."""
    lidar_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    calibration = nusc.get(
        "calibrated_sensor", lidar_data["calibrated_sensor_token"]
    )
    sensor_to_ego = get_transform(calibration["translation"], calibration["rotation"])
    point_cloud = LidarPointCloud.from_file(
        os.path.join(nusc.dataroot, lidar_data["filename"])
    )
    points = point_cloud.points[:3].T
    points_h = np.column_stack((points, np.ones(len(points))))
    points_ego = (sensor_to_ego @ points_h.T).T[:, :3]
    sensor_origin = sensor_to_ego[:2, 3]
    return points_ego, sensor_origin


def main():
    if NuScenes is None:
        raise RuntimeError(
            "Ground-truth generation requires nuScenes dependencies. Install them with "
            "'python -m pip install -r requirements/nuscenes.txt'."
        ) from _NUSCENES_IMPORT_ERROR
    parser = argparse.ArgumentParser(description="Generate observed BEV GT from LiDAR rays")
    parser.add_argument("--dataroot", type=str, default="data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-sweeps", type=int, default=1)
    parser.add_argument("--x-bound", nargs=3, type=float, default=[-50.0, 50.0, 0.5])
    parser.add_argument("--y-bound", nargs=3, type=float, default=[-50.0, 50.0, 0.5])
    parser.add_argument("--sample-token", action="append", default=[])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--ground-method", choices=["plane_ransac", "height", "none"],
        default="plane_ransac",
    )
    parser.add_argument("--ground-distance-threshold", type=float, default=0.20)
    parser.add_argument("--ground-max-slope-degrees", type=float, default=10.0)
    parser.add_argument("--ground-height-threshold", type=float, default=0.25)
    parser.add_argument("--min-range", type=float, default=1.0)
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument("--endpoint-z-min", type=float, default=-1.5)
    parser.add_argument("--endpoint-z-max", type=float, default=3.0)
    parser.add_argument("--min-free-rays", type=int, default=1)
    parser.add_argument("--min-occupied-points", type=int, default=1)
    args = parser.parse_args()

    from bevocc.data import validate_nuscenes_layout
    validate_nuscenes_layout(args.dataroot, args.version, require_sweeps=True)

    if args.output_dir is None:
        args.output_dir = os.path.join(args.dataroot, "bev_gt")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading nuScenes {args.version}...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    if args.num_sweeps != 1:
        raise ValueError(
            "Phase 2 generation supports --num-sweeps 1 only. Dynamic-object "
            "compensation has not been implemented or verified."
        )
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive.")

    ground_config = GroundFilterConfig(
        method=args.ground_method,
        distance_threshold=args.ground_distance_threshold,
        max_slope_degrees=args.ground_max_slope_degrees,
        height_threshold=args.ground_height_threshold,
    )
    raycast_config = RaycastConfig(
        min_range=args.min_range,
        max_range=args.max_range,
        endpoint_z_min=args.endpoint_z_min,
        endpoint_z_max=args.endpoint_z_max,
        min_free_rays=args.min_free_rays,
        min_occupied_points=args.min_occupied_points,
    )
    if args.sample_token:
        requested = set(args.sample_token)
        samples = [sample for sample in nusc.sample if sample["token"] in requested]
        missing = requested.difference(sample["token"] for sample in samples)
        if missing:
            raise ValueError(f"Unknown sample tokens: {sorted(missing)}")
    else:
        samples = list(nusc.sample)
    if args.max_samples is not None:
        samples = samples[:args.max_samples]

    print("Generating observed BEV GT with one LiDAR sweep...")
    print(f"Grid: x={args.x_bound}, y={args.y_bound}")
    print(f"Output: {args.output_dir}")

    generated_stats = []
    generated_tokens = []
    skipped_tokens = []
    for sample in tqdm(samples, desc="Generating GT"):
        token = sample["token"]
        out_path = os.path.join(args.output_dir, f"{token}.npz")

        if os.path.exists(out_path) and not args.overwrite:
            skipped_tokens.append(token)
            continue

        points, sensor_origin = load_keyframe_lidar(nusc, sample)
        target = create_observed_occupancy(
            points,
            x_bound=tuple(args.x_bound),
            y_bound=tuple(args.y_bound),
            sensor_origin=tuple(sensor_origin),
            ground_config=ground_config,
            raycast_config=raycast_config,
            sample_token=token,
            num_sweeps=1,
        )
        save_occupancy_target(out_path, target)
        generated_stats.append(target.statistics)
        generated_tokens.append(token)

    print(f"Done! Generated {len(generated_stats)} new ground-truth files.")
    if generated_stats:
        for key in ("free_percent", "occupied_percent", "unknown_percent"):
            values = [stats[key] for stats in generated_stats]
            print(f"  Mean {key}: {np.mean(values):.3f}%")

    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip()
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parents[1],
            text=True,
        )
        git_diff = subprocess.check_output(
            ["git", "diff", "--binary"], cwd=Path(__file__).resolve().parents[1]
        )
    except (OSError, subprocess.CalledProcessError):
        git_head, git_status, git_diff = None, "unavailable", b""
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "dataset": {
            "dataroot": str(Path(args.dataroot).resolve()),
            "version": args.version,
            "scene_count": len(nusc.scene),
            "sample_count": len(nusc.sample),
        },
        "schema_version": "bevocc-observed-occupancy-v1",
        "generation": {
            "requested_sample_count": len(samples),
            "generated_tokens": generated_tokens,
            "skipped_existing_tokens": skipped_tokens,
            "x_bound": args.x_bound,
            "y_bound": args.y_bound,
            "num_sweeps": args.num_sweeps,
            "ground_filter": ground_config.__dict__,
            "raycast": raycast_config.__dict__,
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "repository": {
            "git_head": git_head,
            "working_tree_status": git_status.splitlines(),
            "working_diff_sha256": hashlib.sha256(git_diff).hexdigest(),
        },
    }
    manifest_path = Path(args.output_dir) / "generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote generation manifest: {manifest_path}")


if __name__ == "__main__":
    main()
