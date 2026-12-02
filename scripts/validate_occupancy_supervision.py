#!/usr/bin/env python3
"""Render and summarize a small set of observed occupancy targets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bevocc.occupancy import (
    GroundFilterConfig,
    OccupancyLabel,
    classify_ground,
    load_occupancy_target,
)
from scripts.generate_gt import load_keyframe_lidar


def render(path, scene_name, token, points, sensor_origin, ground_mask, target):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/bevocc-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    x_bound = target.metadata["grid"]["x_bound"]
    y_bound = target.metadata["grid"]["y_bound"]
    figure, (point_ax, label_ax) = plt.subplots(
        1, 2, figsize=(14, 6.5), constrained_layout=True
    )

    point_ax.scatter(
        points[ground_mask, 0], points[ground_mask, 1], s=0.35,
        c="#2ca02c", alpha=0.35, label="ground returns",
    )
    point_ax.scatter(
        points[~ground_mask, 0], points[~ground_mask, 1], s=0.45,
        c="#d62728", alpha=0.45, label="non-ground returns",
    )
    point_ax.plot(sensor_origin[0], sensor_origin[1], "k^", markersize=9, label="LiDAR origin")
    point_ax.arrow(0, 0, 10, 0, color="red", width=0.12, length_includes_head=True)
    point_ax.arrow(0, 0, 0, 10, color="green", width=0.12, length_includes_head=True)
    point_ax.text(11, 0, "+x forward", color="red", va="center")
    point_ax.text(0, 11, "+y left", color="green", ha="center")
    point_ax.set(
        xlim=(x_bound[0], x_bound[1]), ylim=(y_bound[0], y_bound[1]),
        xlabel="ego x / tensor columns (m)", ylabel="ego y / tensor rows (m)",
        title=(f"LiDAR returns: {len(points):,} total, "
               f"{int(ground_mask.sum()):,} classified ground"),
    )
    point_ax.set_aspect("equal")
    point_ax.grid(alpha=0.2)
    point_ax.legend(loc="lower right", markerscale=5)

    cmap = ListedColormap(["#555555", "#8ecae6", "#d62728"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    label_ax.imshow(
        target.labels, origin="lower",
        extent=(x_bound[0], x_bound[1], y_bound[0], y_bound[1]),
        interpolation="nearest", cmap=cmap, norm=norm,
    )
    label_ax.plot(0, 0, "k^", markersize=9)
    label_ax.arrow(0, 0, 10, 0, color="red", width=0.12, length_includes_head=True)
    label_ax.arrow(0, 0, 0, 10, color="green", width=0.12, length_includes_head=True)
    label_ax.text(11, 0, "+x forward", color="red", va="center")
    label_ax.text(0, 11, "+y left", color="green", ha="center")
    stats = target.statistics
    label_ax.set(
        xlabel="tensor columns = ego x (m)", ylabel="tensor rows = ego y (m)",
        title=(f"FREE {stats['free_percent']:.2f}% | OCCUPIED "
               f"{stats['occupied_percent']:.2f}% | UNKNOWN {stats['unknown_percent']:.2f}%"),
    )
    label_ax.set_aspect("equal")
    label_ax.grid(alpha=0.2)
    label_ax.legend(
        handles=[
            Patch(color="#555555", label="UNKNOWN / invalid"),
            Patch(color="#8ecae6", label="FREE / valid"),
            Patch(color="#d62728", label="OCCUPIED / valid"),
        ],
        loc="lower right",
    )
    figure.suptitle(f"Phase 2 occupancy QA | {scene_name} | {token[:12]}")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-token", action="append", required=True)
    args = parser.parse_args()

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=args.dataroot, verbose=False)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"samples": []}
    for token in args.sample_token:
        sample = nusc.get("sample", token)
        scene = nusc.get("scene", sample["scene_token"])
        target = load_occupancy_target(Path(args.gt_dir) / f"{token}.npz", token)
        points, sensor_origin = load_keyframe_lidar(nusc, sample)
        ground_config = GroundFilterConfig(**target.metadata["ground_filter"])
        ground_mask, ground_stats = classify_ground(points, ground_config)
        if ground_stats["ground_points"] != target.statistics["ground_filter"]["ground_points"]:
            raise AssertionError("Ground filtering was not deterministic during QA replay.")
        output_path = output_dir / f"{scene['name']}_{token[:8]}_occupancy.png"
        render(output_path, scene["name"], token, points, sensor_origin, ground_mask, target)
        report["samples"].append({
            "scene": scene["name"],
            "sample_token": token,
            "statistics": target.statistics,
            "metadata": target.metadata,
            "visualization": str(output_path),
        })
    report_path = output_dir / "occupancy_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
