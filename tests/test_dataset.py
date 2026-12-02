import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from bevocc.data.nuscenes_dataset import NuScenesBEVDataset, collate_fn, validate_nuscenes_layout
from bevocc.occupancy import (
    GroundFilterConfig,
    RaycastConfig,
    create_observed_occupancy,
    save_occupancy_target,
)


class DatasetSplitTests(unittest.TestCase):
    def test_mini_split_mapping(self):
        dataset = object.__new__(NuScenesBEVDataset)
        dataset.nusc = type("FakeNuScenes", (), {"version": "v1.0-mini"})()
        self.assertEqual(dataset._resolve_split("train"), "mini_train")
        self.assertEqual(dataset._resolve_split("val"), "mini_val")

    def test_full_split_is_unchanged(self):
        dataset = object.__new__(NuScenesBEVDataset)
        dataset.nusc = type("FakeNuScenes", (), {"version": "v1.0-trainval"})()
        self.assertEqual(dataset._resolve_split("train"), "train")

    def test_missing_ground_truth_is_a_hard_error(self):
        dataset = object.__new__(NuScenesBEVDataset)
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset.gt_dir = temp_dir
            dataset.expected_bev_shape = (4, 4)
            with self.assertRaisesRegex(FileNotFoundError, "Refusing to substitute"):
                dataset._load_bev_gt("missing-token")

    def test_masked_ground_truth_schema_loads_without_unknown_as_free(self):
        with tempfile.TemporaryDirectory() as directory:
            target = create_observed_occupancy(
                np.array([[2.5, 0.5, 1.0]]),
                x_bound=(0.0, 3.0, 1.0), y_bound=(0.0, 2.0, 1.0),
                sensor_origin=(0.5, 0.5), sample_token="sample-a",
                ground_config=GroundFilterConfig(method="height", min_inliers=3),
                raycast_config=RaycastConfig(min_range=0.0, max_range=10.0),
            )
            save_occupancy_target(Path(directory) / "sample-a.npz", target)
            dataset = NuScenesBEVDataset.__new__(NuScenesBEVDataset)
            dataset.gt_dir = directory
            dataset.expected_bev_shape = (2, 3)
            dataset.expected_grid_bounds = ((0.0, 3.0, 1.0), (0.0, 2.0, 1.0))
            occupancy, valid, labels, metadata = dataset._load_bev_gt("sample-a")
            self.assertEqual(tuple(occupancy.shape), (2, 3))
            self.assertEqual(valid[1, 2].item(), 0.0)
            self.assertEqual(labels[1, 2].item(), 0)
            self.assertEqual(metadata["source_sample_token"], "sample-a")

    def test_missing_dataroot_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = f"{temp_dir}/not-there"
            with self.assertRaisesRegex(FileNotFoundError, "Update config.data.dataroot"):
                validate_nuscenes_layout(missing, "v1.0-mini")

    def test_collate_preserves_scene_boundaries(self):
        item = {
            "images": torch.zeros(1, 3, 2, 2),
            "intrinsics": torch.eye(3).unsqueeze(0),
            "extrinsics": torch.eye(4).unsqueeze(0),
            "bev_gt": torch.zeros(2, 3),
            "bev_valid_mask": torch.ones(2, 3),
            "bev_labels": torch.ones(2, 3, dtype=torch.long),
            "gt_metadata": {"schema_version": "test"},
            "ego_motion": torch.eye(4),
            "sample_token": "sample-a",
            "scene_token": "scene-a",
            "is_first_frame": True,
        }
        batch = collate_fn([item])
        self.assertEqual(batch["scene_tokens"], ["scene-a"])
        self.assertEqual(batch["is_first_frame"], [True])
        self.assertEqual(tuple(batch["bev_valid_mask"].shape), (1, 2, 3))
        self.assertEqual(batch["gt_metadata"][0]["schema_version"], "test")


if __name__ == "__main__":
    unittest.main()
