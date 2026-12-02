#!/usr/bin/env python3
"""Lightweight real-nuScenes validation for Phase 1 geometry.

This script intentionally processes four keyframes and writes only local
diagnostic artifacts. It does not train a model or generate a complete GT set.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bevocc.data import NuScenesBEVDataset
from bevocc.geometry import BEVGrid
from bevocc.models import TemporalSequenceState
from bevocc.occupancy import (
    GroundFilterConfig,
    RaycastConfig,
    create_observed_occupancy,
    save_occupancy_target,
)
from scripts.generate_gt import get_transform, load_keyframe_lidar

LOGGER = logging.getLogger("bevocc.real_geometry")

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_BACK")
ALL_CAMERAS = tuple(NuScenesBEVDataset.CAMERAS)
SCENES = ("scene-0061", "scene-0103", "scene-0553", "scene-0916")
X_BOUND = (-50.0, 50.0, 0.5)
Y_BOUND = (-50.0, 50.0, 0.5)
Z_BOUND = (-5.0, 3.0)
INPUT_SIZE = (256, 704)


def _scene_tokens(nusc, scene):
    tokens = []
    token = scene["first_sample_token"]
    while token:
        tokens.append(token)
        token = nusc.get("sample", token)["next"]
    return tokens


def _select_samples(nusc):
    by_name = {scene["name"]: scene for scene in nusc.scene}
    selected = []
    for scene_name in SCENES:
        tokens = _scene_tokens(nusc, by_name[scene_name])
        selected.append((scene_name, tokens[len(tokens) // 2]))
    return selected


def _reference_lidar_points(nusc, sample):
    """Return keyframe LiDAR points in the LiDAR-keyframe ego frame."""
    points, _ = load_keyframe_lidar(nusc, sample)
    return points


def _project(points_reference, intrinsic, camera_to_reference, image_size):
    points_h = np.concatenate(
        (points_reference, np.ones((len(points_reference), 1))), axis=1
    )
    reference_to_camera = np.linalg.inv(camera_to_reference)
    points_camera = (reference_to_camera @ points_h.T).T[:, :3]
    projected = (intrinsic @ points_camera.T).T
    uv = projected[:, :2] / projected[:, 2:3]
    height, width = image_size
    valid = (
        (points_camera[:, 2] > 1.0)
        & (uv[:, 0] > 1.0)
        & (uv[:, 0] < width - 1.0)
        & (uv[:, 1] > 1.0)
        & (uv[:, 1] < height - 1.0)
    )
    return uv, points_camera[:, 2], valid, points_camera


def _direct_lidar_to_camera(nusc, sample, camera_name):
    lidar_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_calib = nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
    lidar_pose = nusc.get("ego_pose", lidar_data["ego_pose_token"])
    camera_data = nusc.get("sample_data", sample["data"][camera_name])
    camera_calib = nusc.get("calibrated_sensor", camera_data["calibrated_sensor_token"])
    camera_pose = nusc.get("ego_pose", camera_data["ego_pose_token"])

    lidar_to_lidar_ego = get_transform(lidar_calib["translation"], lidar_calib["rotation"])
    lidar_ego_to_global = get_transform(lidar_pose["translation"], lidar_pose["rotation"])
    camera_to_camera_ego = get_transform(camera_calib["translation"], camera_calib["rotation"])
    camera_ego_to_global = get_transform(camera_pose["translation"], camera_pose["rotation"])
    return (
        np.linalg.inv(camera_to_camera_ego)
        @ np.linalg.inv(camera_ego_to_global)
        @ lidar_ego_to_global
        @ lidar_to_lidar_ego
    )


def _denormalize_image(image):
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (image.cpu() * std + mean).permute(1, 2, 0).clamp(0, 1).numpy()


def _render_sample(
    output_path, scene_name, token, item, points, projections, grid, camera_indices
):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/bevocc-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    axes = axes.ravel()
    for plot_index, camera_name in enumerate(CAMERAS):
        camera_index = camera_indices[camera_name]
        ax = axes[plot_index]
        image = _denormalize_image(item["images"][camera_index])
        uv, depth, valid = projections[camera_name]
        ax.imshow(image)
        scatter = ax.scatter(
            uv[valid, 0], uv[valid, 1], c=depth[valid], s=2,
            cmap="turbo", vmin=1, vmax=50, alpha=0.75,
        )
        ax.set_title(f"{camera_name}: {int(valid.sum())} projected points")
        ax.axis("off")
        figure.colorbar(scatter, ax=ax, fraction=0.035, pad=0.01, label="camera depth (m)")

    ax = axes[3]
    ax.imshow(
        grid, origin="lower", extent=(X_BOUND[0], X_BOUND[1], Y_BOUND[0], Y_BOUND[1]),
        cmap="gray_r", interpolation="nearest",
    )
    height_mask = (points[:, 2] >= Z_BOUND[0]) & (points[:, 2] < Z_BOUND[1])
    visible_points = points[height_mask][::8]
    ax.scatter(visible_points[:, 0], visible_points[:, 1], s=0.35, c="tab:blue", alpha=0.35)
    ax.plot(0, 0, "r^", markersize=8, label="ego")
    ax.arrow(0, 0, 12, 0, color="red", width=0.15, length_includes_head=True)
    ax.arrow(0, 0, 0, 12, color="green", width=0.15, length_includes_head=True)
    ax.text(13, 0, "+x forward", color="red", va="center")
    ax.text(0, 13, "+y left", color="green", ha="center")
    ax.set_xlabel("tensor columns = ego x (m)")
    ax.set_ylabel("tensor rows = ego y (m)")
    ax.set_aspect("equal")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    ax.set_title("Canonical BEV: origin='lower', rows=y, columns=x")

    figure.suptitle(f"Phase 1 real-data geometry | {scene_name} | {token[:12]}")
    figure.savefig(output_path, dpi=130)
    plt.close(figure)


def _validate_temporal(nusc, dataset):
    max_prev_link_error = 0
    max_timestamp_violation = 0
    max_transform_error = 0.0
    max_rotation_orthogonality_error = 0.0
    max_rotation_det_error = 0.0
    camera_lidar_offsets_us = []
    sample_intervals_us = []
    ego_translation_m = []
    checked_pairs = 0
    boundary_resets = 0
    retained_states = 0
    state = TemporalSequenceState()
    scene_previous = None

    for index, token in enumerate(dataset.samples):
        sample = nusc.get("sample", token)
        if sample["scene_token"] != scene_previous:
            if sample["prev"] != "":
                max_prev_link_error += 1
            if state.previous([sample["scene_token"]], [True]) is not None:
                raise AssertionError("Temporal state did not reset at a real scene boundary.")
            state.update(torch.ones(1, 1, 1, 1))
            boundary_resets += 1
            scene_previous = sample["scene_token"]
        else:
            if state.previous([sample["scene_token"]], [False]) is None:
                raise AssertionError("Temporal state was lost within a real scene.")
            state.update(torch.ones(1, 1, 1, 1))
            retained_states += 1
            expected_previous = dataset.samples[index - 1]
            if sample["prev"] != expected_previous:
                max_prev_link_error += 1
            previous = nusc.get("sample", expected_previous)
            if sample["timestamp"] <= previous["timestamp"]:
                max_timestamp_violation += 1
            sample_intervals_us.append(sample["timestamp"] - previous["timestamp"])

            motion = dataset._get_ego_motion(sample).numpy()
            current_lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            previous_lidar = nusc.get("sample_data", previous["data"]["LIDAR_TOP"])
            current_pose_record = nusc.get("ego_pose", current_lidar["ego_pose_token"])
            previous_pose_record = nusc.get("ego_pose", previous_lidar["ego_pose_token"])
            current_to_global = get_transform(
                current_pose_record["translation"], current_pose_record["rotation"]
            )
            previous_to_global = get_transform(
                previous_pose_record["translation"], previous_pose_record["rotation"]
            )
            point_previous = np.array([3.0, -2.0, 0.5, 1.0])
            via_motion = motion @ point_previous
            via_global = np.linalg.inv(current_to_global) @ previous_to_global @ point_previous
            max_transform_error = max(max_transform_error, float(np.max(np.abs(via_motion - via_global))))
            rotation = motion[:3, :3]
            max_rotation_orthogonality_error = max(
                max_rotation_orthogonality_error,
                float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))),
            )
            max_rotation_det_error = max(
                max_rotation_det_error, abs(float(np.linalg.det(rotation)) - 1.0)
            )
            ego_translation_m.append(float(np.linalg.norm(motion[:3, 3])))
            checked_pairs += 1

        lidar_timestamp = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])["timestamp"]
        for camera_name in CAMERAS:
            camera_timestamp = nusc.get("sample_data", sample["data"][camera_name])["timestamp"]
            camera_lidar_offsets_us.append(camera_timestamp - lidar_timestamp)

    return {
        "samples_checked": len(dataset.samples),
        "consecutive_pairs_checked": checked_pairs,
        "scene_boundaries_checked": boundary_resets,
        "within_scene_states_retained": retained_states,
        "prev_link_errors": max_prev_link_error,
        "timestamp_order_errors": max_timestamp_violation,
        "sample_interval_us_min": int(min(sample_intervals_us)),
        "sample_interval_us_max": int(max(sample_intervals_us)),
        "ego_translation_m_min": min(ego_translation_m),
        "ego_translation_m_max": max(ego_translation_m),
        "max_point_transform_error": max_transform_error,
        "max_rotation_orthogonality_error": max_rotation_orthogonality_error,
        "max_rotation_determinant_error": max_rotation_det_error,
        "camera_lidar_offset_us_min": int(min(camera_lidar_offsets_us)),
        "camera_lidar_offset_us_max": int(max(camera_lidar_offsets_us)),
    }


def run(args):
    from nuscenes.nuscenes import NuScenes

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = output_dir / "selected_gt"
    gt_dir.mkdir(exist_ok=True)

    nusc = NuScenes(version="v1.0-mini", dataroot=args.dataroot, verbose=False)
    selected = _select_samples(nusc)
    selected_tokens = {token for _, token in selected}

    # Produce genuine one-sweep labels only for samples exercised by the loader.
    for _, token in selected:
        sample = nusc.get("sample", token)
        points, sensor_origin = load_keyframe_lidar(nusc, sample)
        target = create_observed_occupancy(
            points, x_bound=X_BOUND, y_bound=Y_BOUND,
            sensor_origin=tuple(sensor_origin), sample_token=token,
            ground_config=GroundFilterConfig(), raycast_config=RaycastConfig(),
        )
        save_occupancy_target(gt_dir / f"{token}.npz", target)

    data_config = {
        "input_size": INPUT_SIZE,
        "gt_dir": str(gt_dir),
        "cameras": list(ALL_CAMERAS),
    }
    datasets = {
        "mini_train": NuScenesBEVDataset(
            nusc, split="train", config=data_config, expected_bev_shape=(200, 200),
            expected_grid_bounds=(X_BOUND, Y_BOUND),
        ),
        "mini_val": NuScenesBEVDataset(
            nusc, split="val", config=data_config, expected_bev_shape=(200, 200),
            expected_grid_bounds=(X_BOUND, Y_BOUND),
        ),
    }
    token_locations = {
        token: (split, dataset.samples.index(token))
        for split, dataset in datasets.items()
        for token in selected_tokens
        if token in dataset.samples
    }

    report = {
        "dataset": {
            "root": str(Path(args.dataroot).resolve()),
            "scenes": len(nusc.scene),
            "samples": len(nusc.sample),
            "sample_data": len(nusc.sample_data),
        },
        "selected_samples": [],
        "temporal": {},
    }
    grid_definition = BEVGrid(X_BOUND, Y_BOUND)

    for scene_name, token in selected:
        split, index = token_locations[token]
        dataset = datasets[split]
        item = dataset[index]
        sample = nusc.get("sample", token)
        points_reference = _reference_lidar_points(nusc, sample)
        grid = item["bev_labels"].numpy()
        if item["sample_token"] != token:
            raise AssertionError("Dataset loader returned the wrong sample token.")
        if item["scene_token"] != sample["scene_token"]:
            raise AssertionError("Dataset loader returned the wrong scene token.")
        if item["is_first_frame"] != (sample["prev"] == ""):
            raise AssertionError("Dataset loader returned the wrong first-frame flag.")
        if tuple(item["images"].shape) != (len(ALL_CAMERAS), 3, *INPUT_SIZE):
            raise AssertionError(f"Unexpected image shape: {tuple(item['images'].shape)}")
        if tuple(item["intrinsics"].shape) != (len(ALL_CAMERAS), 3, 3):
            raise AssertionError(f"Unexpected intrinsics shape: {tuple(item['intrinsics'].shape)}")
        if tuple(item["extrinsics"].shape) != (len(ALL_CAMERAS), 4, 4):
            raise AssertionError(f"Unexpected extrinsics shape: {tuple(item['extrinsics'].shape)}")
        if tuple(grid.shape) != grid_definition.shape:
            raise AssertionError(f"Unexpected BEV shape: {grid.shape}")

        sample_result = {
            "scene": scene_name,
            "split": split,
            "sample_token": token,
            "timestamp": sample["timestamp"],
            "loader_metadata": {
                "sample_token_matches": True,
                "scene_token_matches": True,
                "is_first_frame": item["is_first_frame"],
            },
            "loader_shapes": {
                "images": list(item["images"].shape),
                "intrinsics": list(item["intrinsics"].shape),
                "extrinsics": list(item["extrinsics"].shape),
                "bev_gt": list(item["bev_gt"].shape),
                "ego_motion": list(item["ego_motion"].shape),
            },
            "cameras": {},
        }
        projections = {}

        lidar_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_calib = nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
        reference_from_lidar = get_transform(lidar_calib["translation"], lidar_calib["rotation"])

        camera_indices = {name: dataset.cameras.index(name) for name in CAMERAS}
        for camera_name in CAMERAS:
            camera_index = camera_indices[camera_name]
            camera_data = nusc.get("sample_data", sample["data"][camera_name])
            camera_calib = nusc.get("calibrated_sensor", camera_data["calibrated_sensor_token"])
            original_intrinsic = np.asarray(camera_calib["camera_intrinsic"])
            resized_intrinsic = item["intrinsics"][camera_index].numpy()
            camera_to_reference = item["extrinsics"][camera_index].numpy()

            scale_x = INPUT_SIZE[1] / camera_data["width"]
            scale_y = INPUT_SIZE[0] / camera_data["height"]
            resize_affine = np.array([
                [scale_x, 0.0, 0.5 * scale_x - 0.5],
                [0.0, scale_y, 0.5 * scale_y - 0.5],
                [0.0, 0.0, 1.0],
            ])
            intrinsic_formula_error = float(np.max(np.abs(
                resize_affine @ original_intrinsic - resized_intrinsic
            )))

            original_uv, original_depth, original_valid, _ = _project(
                points_reference, original_intrinsic, camera_to_reference,
                (camera_data["height"], camera_data["width"]),
            )
            resized_uv, resized_depth, resized_valid, camera_points = _project(
                points_reference, resized_intrinsic, camera_to_reference, INPUT_SIZE
            )
            projections[camera_name] = (resized_uv, resized_depth, resized_valid)

            expected_resized_uv = np.column_stack((
                (original_uv[:, 0] + 0.5) * scale_x - 0.5,
                (original_uv[:, 1] + 0.5) * scale_y - 0.5,
            ))
            # Exclude near-camera/out-of-frame points: perspective division at
            # z~=0 magnifies harmless float32 calibration rounding without
            # measuring the resized image domain used by the model.
            resize_comparison_mask = original_valid & resized_valid
            resize_projection_error = float(np.max(np.abs(
                expected_resized_uv[resize_comparison_mask]
                - resized_uv[resize_comparison_mask]
            )))

            direct_lidar_to_camera = _direct_lidar_to_camera(nusc, sample, camera_name)
            via_reference = np.linalg.inv(camera_to_reference) @ reference_from_lidar
            transform_error = float(np.max(np.abs(direct_lidar_to_camera - via_reference)))
            round_trip = (
                camera_to_reference
                @ np.linalg.inv(camera_to_reference)
                @ np.column_stack((points_reference[:128], np.ones(128))).T
            ).T[:, :3]
            round_trip_error = float(np.max(np.abs(round_trip - points_reference[:128])))

            official_uv, official_depth, _ = nusc.explorer.map_pointcloud_to_image(
                sample["data"]["LIDAR_TOP"], sample["data"][camera_name], min_dist=1.0
            )
            official_count = official_uv.shape[1]
            our_filtered_uv = original_uv[original_valid]
            official_projection_error = (
                float(np.max(np.abs(official_uv[:2].T - our_filtered_uv)))
                if official_count == len(our_filtered_uv) else None
            )

            sample_result["cameras"][camera_name] = {
                "original_intrinsic": original_intrinsic.tolist(),
                "resized_intrinsic": resized_intrinsic.tolist(),
                "resized_intrinsic_formula_max_abs_error": intrinsic_formula_error,
                "camera_lidar_timestamp_offset_us": int(
                    camera_data["timestamp"] - lidar_data["timestamp"]
                ),
                "projected_points_original": int(original_valid.sum()),
                "projected_points_resized": int(resized_valid.sum()),
                "official_projected_points": int(official_count),
                "official_projection_max_abs_pixel_error": official_projection_error,
                "resize_projection_max_abs_pixel_error": resize_projection_error,
                "resize_projection_points_compared": int(resize_comparison_mask.sum()),
                "transform_max_abs_error": transform_error,
                "round_trip_max_abs_error": round_trip_error,
                "positive_depth_points": int((camera_points[:, 2] > 1.0).sum()),
            }

        occupied_rows, occupied_columns = np.nonzero(grid)
        valid_points = points_reference[
            (points_reference[:, 2] >= Z_BOUND[0])
            & (points_reference[:, 2] <= Z_BOUND[1])
            & (points_reference[:, 0] >= X_BOUND[0])
            & (points_reference[:, 0] < X_BOUND[1])
            & (points_reference[:, 1] >= Y_BOUND[0])
            & (points_reference[:, 1] < Y_BOUND[1])
        ]
        point_y_indices, point_x_indices = grid_definition.metric_to_indices(
            torch.from_numpy(valid_points[:, 0]), torch.from_numpy(valid_points[:, 1])
        )
        indexed_validity = item["bev_valid_mask"].numpy()[
            point_y_indices.numpy(), point_x_indices.numpy()
        ]
        origin_row, origin_column = grid_definition.metric_to_indices(
            torch.tensor(0.0), torch.tensor(0.0)
        )
        sample_result["bev"] = {
            "point_count": len(points_reference),
            "occupied_cells": int(grid.sum()),
            "occupied_row_range": [int(occupied_rows.min()), int(occupied_rows.max())],
            "occupied_column_range": [int(occupied_columns.min()), int(occupied_columns.max())],
            "shape_y_x": list(grid.shape),
            "real_points_checked_against_grid_y_x": int(len(valid_points)),
            "real_point_observed_cell_fraction": float(indexed_validity.mean()),
            "origin_row_y": int(origin_row),
            "origin_column_x": int(origin_column),
            "positive_x_points_have_larger_columns": bool(np.all(
                point_x_indices.numpy()[valid_points[:, 0] >= 0] >= int(origin_column)
            )),
            "positive_y_points_have_larger_rows": bool(np.all(
                point_y_indices.numpy()[valid_points[:, 1] >= 0] >= int(origin_row)
            )),
        }
        image_path = output_dir / f"{scene_name}_{token[:8]}_geometry.png"
        _render_sample(
            image_path, scene_name, token, item, points_reference, projections, grid,
            camera_indices,
        )
        sample_result["visualization"] = str(image_path)
        report["selected_samples"].append(sample_result)

    report["temporal"] = {
        split: _validate_temporal(nusc, dataset) for split, dataset in datasets.items()
    }
    report_path = output_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %s", report_path)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--output-dir", default="outputs/phase1_real_data")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))
    run(args)


if __name__ == "__main__":
    main()
