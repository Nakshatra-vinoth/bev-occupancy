import unittest
import tempfile

import torch

from bevocc.data.nuscenes_dataset import NuScenesBEVDataset, collate_fn, validate_nuscenes_layout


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
            "ego_motion": torch.eye(4),
            "sample_token": "sample-a",
            "scene_token": "scene-a",
            "is_first_frame": True,
        }
        batch = collate_fn([item])
        self.assertEqual(batch["scene_tokens"], ["scene-a"])
        self.assertEqual(batch["is_first_frame"], [True])


if __name__ == "__main__":
    unittest.main()
