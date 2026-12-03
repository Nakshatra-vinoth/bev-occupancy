import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bevocc.geometry import BEVGrid
from bevocc.losses import DistanceWeightedBCELoss, MultiScaleLoss
from bevocc.metrics import OccupancyMetrics
from bevocc.occupancy import (
    GroundFilterConfig,
    OccupancyLabel,
    RaycastConfig,
    classify_ground,
    create_observed_occupancy,
    load_occupancy_target,
    ray_cells,
    save_occupancy_target,
)


class RayCastingTests(unittest.TestCase):
    def setUp(self):
        self.grid = BEVGrid((0.0, 5.0, 1.0), (0.0, 5.0, 1.0))
        self.ground = GroundFilterConfig(
            method="height", height_threshold=0.2, min_inliers=3
        )
        self.raycast = RaycastConfig(min_range=0.0, max_range=20.0)

    def target(self, points):
        return create_observed_occupancy(
            np.asarray(points, dtype=np.float64),
            x_bound=self.grid.x_bound,
            y_bound=self.grid.y_bound,
            sensor_origin=(0.5, 0.5),
            ground_config=self.ground,
            raycast_config=self.raycast,
            sample_token="synthetic",
        )

    def test_straight_ray_free_traversal_and_occupied_endpoint(self):
        target = self.target([[4.5, 0.5, 1.0]])
        np.testing.assert_array_equal(
            target.labels[0],
            [OccupancyLabel.FREE] * 4 + [OccupancyLabel.OCCUPIED],
        )
        self.assertTrue(np.all(target.labels[1:] == OccupancyLabel.UNKNOWN))

    def test_diagonal_ray_uses_y_rows_and_x_columns(self):
        self.assertEqual(
            ray_cells((0.5, 0.5), (3.5, 3.5), self.grid),
            [(0, 0), (1, 1), (2, 2), (3, 3)],
        )
        target = self.target([[3.5, 3.5, 1.0]])
        self.assertEqual(target.labels[2, 2], OccupancyLabel.FREE)
        self.assertEqual(target.labels[3, 3], OccupancyLabel.OCCUPIED)

    def test_outside_endpoint_marks_boundary_traversal_free_not_occupied(self):
        target = self.target([[10.0, 0.5, 1.0]])
        self.assertTrue(np.all(target.labels[0] == OccupancyLabel.FREE))
        self.assertEqual(target.statistics["occupied_cells"], 0)
        self.assertEqual(target.statistics["outside_endpoints_used"], 1)

    def test_ground_endpoint_is_free_and_obstacle_wins_conflict(self):
        ground_only = self.target([[3.5, 0.5, 0.0]])
        self.assertEqual(ground_only.labels[0, 3], OccupancyLabel.FREE)
        conflict = self.target([[3.5, 0.5, 0.0], [3.5, 0.5, 1.0]])
        self.assertEqual(conflict.labels[0, 3], OccupancyLabel.OCCUPIED)
        self.assertGreater(conflict.free_count[0, 3], 0)
        self.assertGreater(conflict.occupied_count[0, 3], 0)

    def test_insufficient_occupied_conflict_remains_unknown_not_free(self):
        target = create_observed_occupancy(
            np.array([[3.5, 0.5, 0.0], [3.5, 0.5, 1.0]]),
            x_bound=self.grid.x_bound, y_bound=self.grid.y_bound,
            sensor_origin=(0.5, 0.5), ground_config=self.ground,
            raycast_config=RaycastConfig(
                min_range=0.0, max_range=20.0, min_occupied_points=2
            ),
        )
        self.assertEqual(target.labels[0, 3], OccupancyLabel.UNKNOWN)

    def test_unknown_cells_have_zero_validity(self):
        target = self.target([[2.5, 0.5, 1.0]])
        self.assertEqual(target.labels[4, 4], OccupancyLabel.UNKNOWN)
        self.assertEqual(target.valid_mask[4, 4], 0)
        self.assertEqual(target.occupancy[4, 4], 0)

    def test_canonical_orientation(self):
        grid = BEVGrid((-5.0, 5.0, 1.0), (-5.0, 5.0, 1.0))
        target = create_observed_occupancy(
            np.array([[3.5, 0.5, 1.0], [0.5, 3.5, 1.0]]),
            x_bound=grid.x_bound,
            y_bound=grid.y_bound,
            sensor_origin=(0.5, 0.5),
            ground_config=self.ground,
            raycast_config=self.raycast,
        )
        self.assertEqual(target.labels[5, 8], OccupancyLabel.OCCUPIED)
        self.assertEqual(target.labels[8, 5], OccupancyLabel.OCCUPIED)

    def test_multisweep_is_rejected_without_dynamic_compensation(self):
        with self.assertRaisesRegex(ValueError, "dynamic-object trails"):
            create_observed_occupancy(
                np.array([[1.0, 0.0, 1.0]]), num_sweeps=2,
                ground_config=self.ground,
            )


class GroundFilteringTests(unittest.TestCase):
    def test_deterministic_plane_ransac_separates_ground_and_obstacle(self):
        xs, ys = np.meshgrid(np.linspace(-4, 4, 9), np.linspace(-4, 4, 9))
        ground_points = np.column_stack((xs.ravel(), ys.ravel(), np.zeros(xs.size)))
        points = np.vstack((ground_points, [[2.0, 0.0, 1.0], [-2.0, 1.0, 1.5]]))
        config = GroundFilterConfig(
            method="plane_ransac", distance_threshold=0.05,
            candidate_z_min=-0.2, candidate_z_max=0.2,
            min_inliers=20, ransac_iterations=50, random_seed=7,
        )
        first, stats = classify_ground(points, config)
        second, _ = classify_ground(points, config)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(first[:-2].all())
        self.assertFalse(first[-2:].any())
        self.assertEqual(stats["ground_points"], len(ground_points))
        np.testing.assert_allclose(stats["plane_normal"], [0, 0, 1], atol=1e-7)

    def test_plane_failure_is_explicit(self):
        config = GroundFilterConfig(method="plane_ransac", min_inliers=10)
        with self.assertRaisesRegex(ValueError, "fewer than"):
            classify_ground(np.zeros((3, 3)), config)


class TargetStorageTests(unittest.TestCase):
    def test_metadata_backed_round_trip(self):
        target = create_observed_occupancy(
            np.array([[2.5, 0.5, 1.0]]),
            x_bound=(0.0, 5.0, 1.0), y_bound=(0.0, 5.0, 1.0),
            sensor_origin=(0.5, 0.5), sample_token="token-a",
            ground_config=GroundFilterConfig(method="height", min_inliers=3),
            raycast_config=RaycastConfig(min_range=0.0, max_range=20.0),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "token-a.npz"
            save_occupancy_target(path, target)
            restored = load_occupancy_target(path, expected_token="token-a")
        np.testing.assert_array_equal(restored.labels, target.labels)
        np.testing.assert_array_equal(restored.valid_mask, target.valid_mask)
        self.assertEqual(restored.metadata["num_sweeps"], 1)
        self.assertEqual(
            restored.metadata["grid"]["coordinate_convention"],
            "ego_x_forward_y_left_tensor_row_y_column_x",
        )


class MaskingTests(unittest.TestCase):
    def test_unknown_cells_have_zero_loss_and_gradient(self):
        loss_fn = DistanceWeightedBCELoss(
            x_bound=(0.0, 2.0, 1.0), y_bound=(0.0, 2.0, 1.0),
            alpha=0.0, pos_weight=1.0,
        )
        logits = torch.tensor([[[[0.0, 100.0], [-100.0, 100.0]]]], requires_grad=True)
        target = torch.zeros_like(logits)
        valid = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
        loss = loss_fn(logits, target, valid)
        self.assertAlmostEqual(loss.item(), np.log(2), places=6)
        loss.backward()
        self.assertEqual(logits.grad[0, 0, 0, 1].item(), 0.0)
        self.assertEqual(logits.grad[0, 0, 1, 0].item(), 0.0)
        self.assertEqual(logits.grad[0, 0, 1, 1].item(), 0.0)

    def test_all_unknown_batch_has_differentiable_zero_loss(self):
        criterion = MultiScaleLoss(
            x_bound=(0.0, 2.0, 1.0), y_bound=(0.0, 2.0, 1.0),
            alpha=0.0, pos_weight=1.0, scale_weights=(1.0,),
        )
        logits = torch.randn(1, 1, 2, 2, requires_grad=True)
        loss, _ = criterion([logits], torch.zeros_like(logits), torch.zeros_like(logits))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_metrics_ignore_unknown_for_iou_accuracy_and_weighted_error(self):
        metrics = OccupancyMetrics(
            x_bound=(0.0, 2.0, 1.0), y_bound=(0.0, 2.0, 1.0),
            distance_bins=(0, 10), threshold=0.5,
        )
        target = np.array([[[1, 0], [0, 1]]], dtype=np.float32)
        valid = np.array([[[1, 1], [0, 0]]], dtype=np.float32)
        predictions = np.array([[[0.9, 0.9], [0.9, 0.1]]], dtype=np.float32)
        metrics.update(predictions, target, valid)
        result = metrics.compute()
        self.assertEqual(result["observed_cells"], 2)
        self.assertEqual(result["occupied_cells"], 1)
        self.assertEqual(result["free_cells"], 1)
        self.assertEqual(result["occupied_fraction"], 0.5)
        self.assertEqual(result["free_fraction"], 0.5)
        self.assertEqual(result["occupancy_iou"], 0.5)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertGreater(result["distance_weighted_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
