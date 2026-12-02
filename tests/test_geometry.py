import math
import unittest

import numpy as np
import torch

from bevocc.config import bev_grid_shape
from bevocc.data import (
    compose_sensor_to_reference_ego,
    previous_to_current_ego,
    resize_camera_intrinsics,
)
from bevocc.geometry import BEVGrid, transform_points
from bevocc.models.bev_transform import LiftSplat
from bevocc.occupancy import GroundFilterConfig, RaycastConfig, create_observed_occupancy
from inference import ego_grid_position


class BEVConventionTests(unittest.TestCase):
    def setUp(self):
        self.grid = BEVGrid((-2.0, 4.0, 1.0), (-1.0, 3.0, 1.0))  # nx=6, ny=4

    def test_asymmetric_shape_is_y_then_x(self):
        self.assertEqual(self.grid.shape, (4, 6))
        config = {"model": {"bev_x_bound": [-2.0, 4.0, 1.0], "bev_y_bound": [-1.0, 3.0, 1.0]}}
        self.assertEqual(bev_grid_shape(config), (4, 6))

    def test_metric_index_round_trip_at_cell_centers(self):
        iy = torch.tensor([0, 1, 3])
        ix = torch.tensor([0, 4, 5])
        x, y = self.grid.indices_to_metric(iy, ix)
        iy_round, ix_round = self.grid.metric_to_indices(x, y)
        torch.testing.assert_close(iy_round, iy)
        torch.testing.assert_close(ix_round, ix)

    def test_visualized_ego_origin_uses_metric_bounds_not_array_midpoint(self):
        # The origin lies on cell boundaries and is plotted continuously.
        self.assertEqual(ego_grid_position((-2.0, 4.0, 1.0), (-1.0, 3.0, 1.0)), (1.5, 0.5))

    def test_lift_splat_and_gt_use_same_y_x_axis_order(self):
        points = np.array([[1.2, 2.2, 0.0]], dtype=np.float32)
        gt = create_observed_occupancy(
            points, x_bound=self.grid.x_bound, y_bound=self.grid.y_bound,
            sensor_origin=(0.0, 0.0),
            ground_config=GroundFilterConfig(method="none"),
            raycast_config=RaycastConfig(min_range=0.0, max_range=10.0),
        )
        self.assertEqual(gt.occupancy.shape, (4, 6))
        self.assertEqual(gt.occupancy[3, 3], 1.0)  # iy=3, ix=3

        lift = LiftSplat(
            feat_dim=1, depth_channels=1, x_bound=self.grid.x_bound,
            y_bound=self.grid.y_bound, z_bound=(-1.0, 1.0, 2.0),
            depth_min=1.0, depth_max=1.0,
        )
        geom = torch.tensor(points).view(1, 1, 1, 1, 1, 3)
        features = torch.ones(1, 1, 1, 1, 1, 1)
        bev = lift.voxel_pooling(geom, features)
        self.assertEqual(tuple(bev.shape), (1, 1, 4, 6))
        self.assertEqual(bev[0, 0, 3, 3].item(), 1.0)

    def test_lift_splat_preserves_dtype_and_filters_height(self):
        lift = LiftSplat(
            feat_dim=1, depth_channels=1, x_bound=self.grid.x_bound,
            y_bound=self.grid.y_bound, z_bound=(-1.0, 1.0, 2.0),
            depth_min=1.0, depth_max=1.0,
        )
        geometry = torch.tensor(
            [[1.2, 2.2, 0.0], [1.2, 2.2, 1.0]], dtype=torch.float64
        ).view(1, 1, 2, 1, 1, 3)
        features = torch.ones(1, 1, 2, 1, 1, 1, dtype=torch.float64)
        bev = lift.voxel_pooling(geometry, features)
        self.assertEqual(bev.dtype, torch.float64)
        # z=1 is the exclusive upper bound, so only one point is accumulated.
        self.assertEqual(bev[0, 0, 3, 3].item(), 1.0)

    def test_homogeneous_translation_rotation_and_round_trip(self):
        angle = math.pi / 2
        transform = torch.tensor([
            [math.cos(angle), -math.sin(angle), 0.0, 2.0],
            [math.sin(angle), math.cos(angle), 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ])
        points = torch.tensor([[1.0, 0.0, 2.0], [0.0, 2.0, -1.0]])
        transformed = transform_points(transform, points)
        restored = transform_points(torch.linalg.inv(transform), transformed)
        torch.testing.assert_close(restored, points, atol=1e-6, rtol=1e-6)


class CameraTransformTests(unittest.TestCase):
    def test_intrinsic_resize_scales_rows_without_mutating_input(self):
        intrinsic = np.array([[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]])
        resized = resize_camera_intrinsics(intrinsic, (100, 200), (50, 50))
        np.testing.assert_allclose(
            resized,
            [[25.0, 0.0, 12.125], [0.0, 60.0, 19.75], [0.0, 0.0, 1.0]],
        )
        self.assertEqual(intrinsic[0, 0], 100.0)

    def test_sensor_to_reference_composition_and_round_trip(self):
        sensor_to_ego = np.eye(4)
        sensor_to_ego[0, 3] = 1.0
        camera_ego_to_global = np.eye(4)
        camera_ego_to_global[1, 3] = 4.0
        reference_ego_to_global = np.eye(4)
        reference_ego_to_global[0, 3] = 3.0
        composed = compose_sensor_to_reference_ego(
            sensor_to_ego, camera_ego_to_global, reference_ego_to_global
        )
        point_sensor = np.array([2.0, 1.0, 0.0, 1.0])
        point_reference = composed @ point_sensor
        np.testing.assert_allclose(point_reference[:3], [0.0, 5.0, 0.0])
        np.testing.assert_allclose(np.linalg.inv(composed) @ point_reference, point_sensor)

    def test_previous_to_current_ego_with_rotation(self):
        previous_to_global = np.eye(4)
        previous_to_global[0, 3] = 2.0
        current_to_global = np.array([
            [0.0, -1.0, 0.0, 2.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        motion = previous_to_current_ego(previous_to_global, current_to_global)
        point_previous = np.array([1.0, 0.0, 0.0, 1.0])
        point_global = previous_to_global @ point_previous
        np.testing.assert_allclose(motion @ point_previous, np.linalg.inv(current_to_global) @ point_global)

    def test_frustum_projection_and_cache_key_include_shape_dtype(self):
        lift = LiftSplat(
            feat_dim=1, depth_channels=1, x_bound=(-2.0, 2.0, 1.0),
            y_bound=(-2.0, 2.0, 1.0), z_bound=(-10.0, 10.0, 20.0),
            depth_min=2.0, depth_max=2.0,
        )
        intrinsic = torch.tensor([[[[4.0, 0.0, 3.5], [0.0, 4.0, 3.5], [0.0, 0.0, 1.0]]]])
        extrinsic = torch.eye(4).view(1, 1, 4, 4)
        geometry = lift.get_geometry(intrinsic, extrinsic, 2, 2, 8, 8)
        # Top-left feature center maps to image (1.5,1.5), hence camera (-1,-1,2).
        torch.testing.assert_close(geometry[0, 0, 0, 0, 0], torch.tensor([-1.0, -1.0, 2.0]))
        lift.get_geometry(intrinsic, extrinsic, 4, 2, 8, 8)
        lift.get_geometry(intrinsic.double(), extrinsic.double(), 2, 2, 8, 8)
        self.assertEqual(len(lift._frustum_cache), 3)
        self.assertEqual({key[4:6] for key in lift._frustum_cache}, {("cpu", None)})


if __name__ == "__main__":
    unittest.main()
