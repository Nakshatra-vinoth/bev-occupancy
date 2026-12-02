"""Observed BEV occupancy supervision from LiDAR rays.

The learning representation is binary occupancy plus an explicit validity
mask. A three-state label grid is also retained for inspection:

* UNKNOWN = 0: no sufficient ray observation; excluded from learning/metrics.
* FREE = 1: traversed by at least ``min_free_rays`` valid rays.
* OCCUPIED = 2: contains at least ``min_occupied_points`` non-ground endpoints.

Occupied evidence takes precedence over free evidence in a cell.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
import json
from pathlib import Path

import numpy as np

from bevocc.geometry import BEVGrid


SCHEMA_VERSION = "bevocc-observed-occupancy-v1"


class OccupancyLabel(IntEnum):
    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2


@dataclass(frozen=True)
class GroundFilterConfig:
    """Configuration for deterministic geometric ground classification."""

    method: str = "plane_ransac"
    distance_threshold: float = 0.20
    max_slope_degrees: float = 10.0
    candidate_z_min: float = -1.5
    candidate_z_max: float = 0.5
    candidate_max_range: float = 40.0
    ransac_iterations: int = 200
    min_inliers: int = 100
    random_seed: int = 0
    height_threshold: float = 0.25

    def __post_init__(self):
        if self.method not in {"plane_ransac", "height", "none"}:
            raise ValueError(f"Unsupported ground-filter method: {self.method!r}")
        if self.distance_threshold <= 0 or self.max_slope_degrees < 0:
            raise ValueError("Ground distance threshold must be positive and slope non-negative.")
        if self.candidate_z_max <= self.candidate_z_min:
            raise ValueError("candidate_z_max must be greater than candidate_z_min.")
        if self.ransac_iterations <= 0 or self.min_inliers < 3:
            raise ValueError("RANSAC requires positive iterations and at least three inliers.")


@dataclass(frozen=True)
class RaycastConfig:
    """Configuration for 2D observed occupancy ray casting."""

    min_range: float = 1.0
    max_range: float = 50.0
    endpoint_z_min: float = -1.5
    endpoint_z_max: float = 3.0
    min_free_rays: int = 1
    min_occupied_points: int = 1

    def __post_init__(self):
        if self.min_range < 0 or self.max_range <= self.min_range:
            raise ValueError("Ray ranges must satisfy 0 <= min_range < max_range.")
        if self.endpoint_z_max <= self.endpoint_z_min:
            raise ValueError("endpoint_z_max must be greater than endpoint_z_min.")
        if self.min_free_rays < 1 or self.min_occupied_points < 1:
            raise ValueError("Observation thresholds must be positive integers.")


@dataclass
class OccupancyTarget:
    occupancy: np.ndarray
    valid_mask: np.ndarray
    labels: np.ndarray
    free_count: np.ndarray
    occupied_count: np.ndarray
    metadata: dict
    statistics: dict


def _fit_plane_svd(points: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal
    offset = -float(normal @ centroid)
    return normal, offset


def classify_ground(
    points: np.ndarray, config: GroundFilterConfig
) -> tuple[np.ndarray, dict]:
    """Classify ground returns and return reproducibility statistics.

    ``plane_ransac`` fits a low-slope plane using low-height, near-range
    candidates, then classifies returns within ``distance_threshold`` of that
    plane. Failure is explicit rather than silently falling back to a heuristic.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N,3), got {points.shape}")
    finite = np.isfinite(points).all(axis=1)
    ground = np.zeros(len(points), dtype=bool)
    stats = {
        "method": config.method,
        "finite_points": int(finite.sum()),
        "candidate_points": 0,
        "ground_points": 0,
        "plane_normal": None,
        "plane_offset": None,
    }
    if config.method == "none":
        return ground, stats
    if config.method == "height":
        ground = finite & (points[:, 2] <= config.height_threshold)
        stats["candidate_points"] = int(finite.sum())
        stats["ground_points"] = int(ground.sum())
        return ground, stats

    radial = np.linalg.norm(points[:, :2], axis=1)
    candidate_mask = (
        finite
        & (points[:, 2] >= config.candidate_z_min)
        & (points[:, 2] <= config.candidate_z_max)
        & (radial <= config.candidate_max_range)
    )
    candidates = points[candidate_mask]
    stats["candidate_points"] = int(len(candidates))
    if len(candidates) < config.min_inliers:
        raise ValueError(
            f"Ground-plane fit has {len(candidates)} candidates, fewer than "
            f"min_inliers={config.min_inliers}. Adjust the filter explicitly."
        )

    rng = np.random.default_rng(config.random_seed)
    best_inliers = None
    best_count = -1
    max_tilt_cos = np.cos(np.deg2rad(config.max_slope_degrees))
    for _ in range(config.ransac_iterations):
        sample = candidates[rng.choice(len(candidates), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if normal[2] < 0:
            normal = -normal
        if normal[2] < max_tilt_cos:
            continue
        offset = -normal @ sample[0]
        inliers = np.abs(candidates @ normal + offset) <= config.distance_threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < config.min_inliers:
        raise ValueError(
            "Unable to fit a sufficiently supported low-slope ground plane; "
            "labels were not generated."
        )
    normal, offset = _fit_plane_svd(candidates[best_inliers])
    if normal[2] < max_tilt_cos:
        raise ValueError("Refined ground plane exceeds max_slope_degrees.")
    refined_candidate_inliers = (
        np.abs(candidates @ normal + offset) <= config.distance_threshold
    )
    ground = finite & (np.abs(points @ normal + offset) <= config.distance_threshold)
    stats.update({
        "ground_points": int(ground.sum()),
        "plane_normal": normal.tolist(),
        "plane_offset": float(offset),
        "plane_inliers": int(refined_candidate_inliers.sum()),
    })
    return ground, stats


def _clip_segment_to_grid(start, end, grid: BEVGrid):
    """Liang-Barsky clipping for a closed-open BEV rectangle."""
    x_min, x_max, _ = grid.x_bound
    y_min, y_max, _ = grid.y_bound
    upper_x = np.nextafter(x_max, x_min)
    upper_y = np.nextafter(y_max, y_min)
    delta = end - start
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-delta[0], start[0] - x_min),
        (delta[0], upper_x - start[0]),
        (-delta[1], start[1] - y_min),
        (delta[1], upper_y - start[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        ratio = q / p
        if p < 0:
            t0 = max(t0, ratio)
        else:
            t1 = min(t1, ratio)
        if t0 > t1:
            return None
    return start + t0 * delta, start + t1 * delta


def ray_cells(start_xy, end_xy, grid: BEVGrid) -> list[tuple[int, int]]:
    """Return ordered ``(iy, ix)`` cells intersected by a metric ray segment."""
    start = np.asarray(start_xy, dtype=np.float64)
    end = np.asarray(end_xy, dtype=np.float64)
    clipped = _clip_segment_to_grid(start, end, grid)
    if clipped is None:
        return []
    start, end = clipped
    dx, dy = end - start
    ix = int(np.floor((start[0] - grid.x_bound[0]) / grid.x_bound[2]))
    iy = int(np.floor((start[1] - grid.y_bound[0]) / grid.y_bound[2]))
    end_ix = int(np.floor((end[0] - grid.x_bound[0]) / grid.x_bound[2]))
    end_iy = int(np.floor((end[1] - grid.y_bound[0]) / grid.y_bound[2]))
    ix = min(max(ix, 0), grid.nx - 1)
    iy = min(max(iy, 0), grid.ny - 1)
    end_ix = min(max(end_ix, 0), grid.nx - 1)
    end_iy = min(max(end_iy, 0), grid.ny - 1)

    step_x = 0 if abs(dx) < 1e-12 else (1 if dx > 0 else -1)
    step_y = 0 if abs(dy) < 1e-12 else (1 if dy > 0 else -1)
    if step_x:
        boundary_x = grid.x_bound[0] + (ix + (step_x > 0)) * grid.x_bound[2]
        t_max_x = (boundary_x - start[0]) / dx
        t_delta_x = grid.x_bound[2] / abs(dx)
    else:
        t_max_x = t_delta_x = np.inf
    if step_y:
        boundary_y = grid.y_bound[0] + (iy + (step_y > 0)) * grid.y_bound[2]
        t_max_y = (boundary_y - start[1]) / dy
        t_delta_y = grid.y_bound[2] / abs(dy)
    else:
        t_max_y = t_delta_y = np.inf

    cells = []
    for _ in range(grid.nx + grid.ny + 2):
        cells.append((iy, ix))
        if ix == end_ix and iy == end_iy:
            return cells
        if t_max_x < t_max_y:
            ix += step_x
            t_max_x += t_delta_x
        elif t_max_y < t_max_x:
            iy += step_y
            t_max_y += t_delta_y
        else:
            ix += step_x
            iy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
        if not (0 <= ix < grid.nx and 0 <= iy < grid.ny):
            return cells
    raise RuntimeError("Ray traversal exceeded the finite grid bound.")


def create_observed_occupancy(
    points: np.ndarray,
    *,
    x_bound=(-50.0, 50.0, 0.5),
    y_bound=(-50.0, 50.0, 0.5),
    sensor_origin=(0.0, 0.0),
    ground_config=GroundFilterConfig(),
    raycast_config=RaycastConfig(),
    sample_token: str | None = None,
    num_sweeps: int = 1,
) -> OccupancyTarget:
    """Create observed-free/occupied/unknown supervision from one LiDAR sweep."""
    if num_sweeps != 1:
        raise ValueError(
            "Observed occupancy generation currently requires num_sweeps=1. "
            "Ego-only aggregation would create uncorrected dynamic-object trails."
        )
    grid = BEVGrid(tuple(x_bound), tuple(y_bound))
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N,3), got {points.shape}")
    sensor_origin = np.asarray(sensor_origin, dtype=np.float64)
    if sensor_origin.shape != (2,):
        raise ValueError("sensor_origin must contain metric (x,y).")

    ground_mask, ground_stats = classify_ground(points, ground_config)
    finite = np.isfinite(points).all(axis=1)
    ranges = np.linalg.norm(points[:, :2] - sensor_origin[None], axis=1)
    valid_ray = (
        finite
        & (ranges >= raycast_config.min_range)
        & (ranges <= raycast_config.max_range)
        & (points[:, 2] >= raycast_config.endpoint_z_min)
        & (points[:, 2] <= raycast_config.endpoint_z_max)
    )
    free_count = np.zeros(grid.shape, dtype=np.uint16)
    occupied_count = np.zeros(grid.shape, dtype=np.uint16)
    rays_used = 0
    obstacle_endpoints = 0
    ground_endpoints = 0
    outside_endpoints = 0

    for point, is_ground in zip(points[valid_ray], ground_mask[valid_ray]):
        cells = ray_cells(sensor_origin, point[:2], grid)
        if not cells:
            continue
        endpoint_inside = (
            grid.x_bound[0] <= point[0] < grid.x_bound[1]
            and grid.y_bound[0] <= point[1] < grid.y_bound[1]
        )
        occupied_endpoint = endpoint_inside and not is_ground
        free_cells = cells[:-1] if occupied_endpoint else cells
        for iy, ix in free_cells:
            if free_count[iy, ix] < np.iinfo(np.uint16).max:
                free_count[iy, ix] += 1
        if occupied_endpoint:
            iy, ix = cells[-1]
            if occupied_count[iy, ix] < np.iinfo(np.uint16).max:
                occupied_count[iy, ix] += 1
            obstacle_endpoints += 1
        elif is_ground and endpoint_inside:
            ground_endpoints += 1
        elif not endpoint_inside:
            outside_endpoints += 1
        rays_used += 1

    labels = np.full(grid.shape, OccupancyLabel.UNKNOWN, dtype=np.uint8)
    # Any occupied endpoint evidence vetoes FREE. If it does not meet the
    # occupied threshold, the conservative result is UNKNOWN rather than free.
    labels[
        (free_count >= raycast_config.min_free_rays) & (occupied_count == 0)
    ] = OccupancyLabel.FREE
    labels[occupied_count >= raycast_config.min_occupied_points] = OccupancyLabel.OCCUPIED
    valid_mask = labels != OccupancyLabel.UNKNOWN
    occupancy = labels == OccupancyLabel.OCCUPIED
    cell_count = labels.size
    stats = {
        "input_points": int(len(points)),
        "finite_points": int(finite.sum()),
        "rays_used": int(rays_used),
        "points_rejected": int(len(points) - valid_ray.sum()),
        "rejected_nonfinite": int((~finite).sum()),
        "rejected_below_min_range": int((finite & (ranges < raycast_config.min_range)).sum()),
        "rejected_beyond_max_range": int((finite & (ranges > raycast_config.max_range)).sum()),
        "rejected_below_z_min": int((finite & (points[:, 2] < raycast_config.endpoint_z_min)).sum()),
        "rejected_above_z_max": int((finite & (points[:, 2] > raycast_config.endpoint_z_max)).sum()),
        "rejection_reason_counts_may_overlap": True,
        "ground_endpoints_used": int(ground_endpoints),
        "obstacle_endpoints_used": int(obstacle_endpoints),
        "outside_endpoints_used": int(outside_endpoints),
        "free_cells": int((labels == OccupancyLabel.FREE).sum()),
        "occupied_cells": int((labels == OccupancyLabel.OCCUPIED).sum()),
        "unknown_cells": int((labels == OccupancyLabel.UNKNOWN).sum()),
        "free_percent": float(100 * (labels == OccupancyLabel.FREE).sum() / cell_count),
        "occupied_percent": float(100 * (labels == OccupancyLabel.OCCUPIED).sum() / cell_count),
        "unknown_percent": float(100 * (labels == OccupancyLabel.UNKNOWN).sum() / cell_count),
        "ground_filter": ground_stats,
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source_sample_token": sample_token,
        "num_sweeps": num_sweeps,
        "grid": {
            "x_bound": list(grid.x_bound),
            "y_bound": list(grid.y_bound),
            "shape_y_x": list(grid.shape),
            "coordinate_convention": "ego_x_forward_y_left_tensor_row_y_column_x",
        },
        "ground_filter": asdict(ground_config),
        "raycast": asdict(raycast_config),
        "occupancy_semantics": {
            "UNKNOWN": int(OccupancyLabel.UNKNOWN),
            "FREE": int(OccupancyLabel.FREE),
            "OCCUPIED": int(OccupancyLabel.OCCUPIED),
            "learning_representation": "binary_occupancy_plus_valid_mask",
        },
    }
    return OccupancyTarget(
        occupancy=occupancy.astype(np.uint8),
        valid_mask=valid_mask.astype(np.uint8),
        labels=labels,
        free_count=free_count,
        occupied_count=occupied_count,
        metadata=metadata,
        statistics=stats,
    )


def save_occupancy_target(path: str | Path, target: OccupancyTarget) -> None:
    """Write one compressed, metadata-backed target atomically enough for offline use."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Observed occupancy targets must use the .npz extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        occupancy=target.occupancy,
        valid_mask=target.valid_mask,
        labels=target.labels,
        metadata=np.array(json.dumps(target.metadata, sort_keys=True)),
        statistics=np.array(json.dumps(target.statistics, sort_keys=True)),
    )


def load_occupancy_target(path: str | Path, expected_token: str | None = None) -> OccupancyTarget:
    """Load and strictly validate a metadata-backed occupancy target."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = {"occupancy", "valid_mask", "labels", "metadata", "statistics"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Occupancy target {path} is missing arrays: {sorted(missing)}")
        occupancy = data["occupancy"]
        valid_mask = data["valid_mask"]
        labels = data["labels"]
        metadata = json.loads(data["metadata"].item())
        statistics = json.loads(data["statistics"].item())
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported occupancy schema in {path}: {metadata.get('schema_version')!r}"
        )
    if expected_token is not None and metadata.get("source_sample_token") != expected_token:
        raise ValueError(f"Occupancy target token does not match {expected_token}: {path}")
    if occupancy.shape != valid_mask.shape or occupancy.shape != labels.shape:
        raise ValueError(f"Occupancy arrays have inconsistent shapes in {path}.")
    if not np.isin(occupancy, [0, 1]).all() or not np.isin(valid_mask, [0, 1]).all():
        raise ValueError(f"Occupancy and validity arrays must be binary in {path}.")
    if not np.isin(labels, [label.value for label in OccupancyLabel]).all():
        raise ValueError(f"Label grid contains unknown semantic values in {path}.")
    expected_valid = labels != OccupancyLabel.UNKNOWN
    expected_occupancy = labels == OccupancyLabel.OCCUPIED
    if not np.array_equal(valid_mask.astype(bool), expected_valid):
        raise ValueError(f"valid_mask is inconsistent with semantic labels in {path}.")
    if not np.array_equal(occupancy.astype(bool), expected_occupancy):
        raise ValueError(f"occupancy is inconsistent with semantic labels in {path}.")
    return OccupancyTarget(
        occupancy=occupancy.astype(np.uint8),
        valid_mask=valid_mask.astype(np.uint8),
        labels=labels.astype(np.uint8),
        free_count=np.empty((0, 0), dtype=np.uint16),
        occupied_count=np.empty((0, 0), dtype=np.uint16),
        metadata=metadata,
        statistics=statistics,
    )
