# data/nuscenes_dataset.py
"""
nuScenes dataset for BEV occupancy training.

Loads multi-camera images, camera calibration, ego-motion,
and BEV ground truth generated from LiDAR point clouds.
"""

import os
import logging
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from bevocc.occupancy import load_occupancy_target

LOGGER = logging.getLogger(__name__)


def compose_sensor_to_reference_ego(sensor_to_ego, ego_to_global, reference_ego_to_global):
    """Return ``T_reference_ego_from_sensor``.

    nuScenes calibration is sensor -> ego at the sensor timestamp. Cameras are
    asynchronous, so projection into the keyframe BEV additionally requires
    camera-time ego -> global -> reference-time ego.
    """
    return np.linalg.inv(reference_ego_to_global) @ ego_to_global @ sensor_to_ego


def previous_to_current_ego(previous_ego_to_global, current_ego_to_global):
    """Return ``T_current_ego_from_previous_ego``."""
    return np.linalg.inv(current_ego_to_global) @ previous_ego_to_global


def resize_camera_intrinsics(intrinsics, original_size, target_size):
    """Transform intrinsics under half-pixel-center image resizing."""
    original_h, original_w = original_size
    target_h, target_w = target_size
    scale_x = target_w / original_w
    scale_y = target_h / original_h
    resize = np.array([
        [scale_x, 0.0, 0.5 * scale_x - 0.5],
        [0.0, scale_y, 0.5 * scale_y - 0.5],
        [0.0, 0.0, 1.0],
    ])
    return resize @ np.asarray(intrinsics, dtype=np.float64)


def validate_nuscenes_layout(dataroot, version, require_sweeps=False):
    """Fail early with actionable errors for an incomplete nuScenes checkout."""
    root = Path(dataroot).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"nuScenes dataroot does not exist: {root}. Update config.data.dataroot "
            "or download/extract the dataset first."
        )
    required = [root / version, root / "samples"]
    if require_sweeps:
        required.append(root / "sweeps")
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "nuScenes dataroot is incomplete; missing required directories: " + ", ".join(missing)
        )
    return root

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from pyquaternion import Quaternion
except ImportError as exc:  # Optional for synthetic/model-only workflows.
    NuScenes = None
    create_splits_scenes = None
    Quaternion = None
    _NUSCENES_IMPORT_ERROR = exc
else:
    _NUSCENES_IMPORT_ERROR = None


class NuScenesBEVDataset(Dataset):
    """
    nuScenes dataset for BEV occupancy prediction.

    Each sample provides:
    - 6 camera images (resized)
    - Camera intrinsics and extrinsics
    - BEV occupancy ground truth (from LiDAR)
    - Ego-motion between consecutive frames (for temporal fusion)
    """

    CAMERAS = [
        "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
    ]

    def __init__(self, nusc, split="train", config=None, expected_bev_shape=None,
                 expected_grid_bounds=None):
        """
        Args:
            nusc: NuScenes instance
            split: "train" or "val"
            config: data config dict
        """
        self.nusc = nusc
        self.config = config or {}
        self.input_size = self.config.get("input_size", (256, 704))
        self.gt_dir = self.config.get("gt_dir", "data/nuscenes/bev_gt")
        self.cameras = tuple(self.config.get("cameras", self.CAMERAS))
        self.expected_bev_shape = expected_bev_shape
        self.expected_grid_bounds = expected_grid_bounds

        if create_splits_scenes is None:
            raise RuntimeError(
                "nuScenes support is unavailable. Install the project dataset dependencies "
                "with 'python -m pip install -r requirements/nuscenes.txt'."
            ) from _NUSCENES_IMPORT_ERROR
        if not os.path.isdir(self.gt_dir):
            raise FileNotFoundError(
                f"Ground-truth directory does not exist: {self.gt_dir}. "
                "Generate labels with scripts/generate_gt.py before training or evaluation."
            )

        # Get scene splits
        splits = create_splits_scenes()
        resolved_split = self._resolve_split(split)
        if resolved_split not in splits:
            raise ValueError(
                f"Unknown nuScenes split {split!r} (resolved to {resolved_split!r}). "
                f"Available splits: {sorted(splits)}"
            )
        scene_names = splits[resolved_split]

        # Collect all sample tokens for the split
        self.samples = []
        for scene in self.nusc.scene:
            if scene["name"] in scene_names:
                sample_token = scene["first_sample_token"]
                while sample_token:
                    self.samples.append(sample_token)
                    sample = self.nusc.get("sample", sample_token)
                    sample_token = sample["next"]

        if not self.samples:
            raise RuntimeError(
                f"No samples found for split {resolved_split!r} in dataset version "
                f"{self.nusc.version!r}. Check that dataroot and version match."
            )
        LOGGER.info(
            "Loaded nuScenes split=%s (requested=%s), version=%s, samples=%d",
            resolved_split, split, self.nusc.version, len(self.samples),
        )

    def _resolve_split(self, split):
        """Map conventional train/val names to the official mini split names."""
        if self.nusc.version == "v1.0-mini":
            return {"train": "mini_train", "val": "mini_val"}.get(split, split)
        return split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_token = self.samples[idx]
        sample = self.nusc.get("sample", sample_token)

        # The LIDAR_TOP keyframe ego pose defines the common BEV reference.
        reference_data = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        reference_pose = self.nusc.get("ego_pose", reference_data["ego_pose_token"])
        T_reference_ego_to_global = self._get_transform(
            reference_pose["translation"], reference_pose["rotation"]
        )

        images = []
        intrinsics_list = []
        extrinsics_list = []

        for cam_name in self.cameras:
            if cam_name not in sample["data"]:
                raise KeyError(f"Camera {cam_name!r} is missing from sample {sample_token}.")
            cam_data = self.nusc.get("sample_data", sample["data"][cam_name])

            # Load and resize image
            img_path = os.path.join(self.nusc.dataroot, cam_data["filename"])
            img = Image.open(img_path).convert("RGB")
            orig_w, orig_h = img.size
            img = img.resize((self.input_size[1], self.input_size[0]), Image.BILINEAR)

            # Normalize to [0, 1] then ImageNet normalization
            img_np = np.array(img).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_np = (img_np - mean) / std
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
            images.append(img_tensor)

            # Camera intrinsics
            cam_calib = self.nusc.get(
                "calibrated_sensor", cam_data["calibrated_sensor_token"]
            )
            K = resize_camera_intrinsics(
                cam_calib["camera_intrinsic"], (orig_h, orig_w), self.input_size
            )
            intrinsics_list.append(torch.from_numpy(K).float())

            # Extrinsics: camera → ego frame
            # Translation and rotation from calibrated_sensor
            T_cam_to_camera_ego = self._get_transform(
                cam_calib["translation"], cam_calib["rotation"]
            )

            # Ego → global (for the camera's timestamp)
            ego_pose = self.nusc.get("ego_pose", cam_data["ego_pose_token"])
            T_camera_ego_to_global = self._get_transform(
                ego_pose["translation"], ego_pose["rotation"]
            )

            T_camera_to_reference_ego = compose_sensor_to_reference_ego(
                T_cam_to_camera_ego,
                T_camera_ego_to_global,
                T_reference_ego_to_global,
            )
            extrinsics_list.append(torch.from_numpy(T_camera_to_reference_ego).float())

        images = torch.stack(images)          # (N, 3, H, W)
        intrinsics = torch.stack(intrinsics_list)  # (N, 3, 3)
        extrinsics = torch.stack(extrinsics_list)  # (N, 4, 4)

        # Load binary occupancy plus explicit observation validity.
        bev_gt, bev_valid_mask, bev_labels, gt_metadata = self._load_bev_gt(sample_token)

        # Ego motion maps previous-ego coordinates into current-ego coordinates.
        ego_motion = self._get_ego_motion(sample)

        return {
            "images": images,              # (N, 3, H, W)
            "intrinsics": intrinsics,      # (N, 3, 3)
            "extrinsics": extrinsics,      # (N, 4, 4)
            "bev_gt": bev_gt,              # (H_bev, W_bev)
            "bev_valid_mask": bev_valid_mask,  # (H_bev, W_bev)
            "bev_labels": bev_labels,      # UNKNOWN/FREE/OCCUPIED semantic grid
            "gt_metadata": gt_metadata,
            "ego_motion": ego_motion,      # (4, 4)
            "sample_token": sample_token,
            "scene_token": sample["scene_token"],
            "is_first_frame": sample["prev"] == "",
        }

    def _load_bev_gt(self, sample_token):
        """Load and validate one ground-truth grid without silent substitution."""
        gt_path = os.path.join(self.gt_dir, f"{sample_token}.npz")
        if not os.path.isfile(gt_path):
            legacy_path = os.path.join(self.gt_dir, f"{sample_token}.npy")
            if os.path.isfile(legacy_path):
                raise ValueError(
                    f"Legacy return-only target found at {legacy_path}. It has no observation "
                    "mask and cannot be used for Phase 2; regenerate it with scripts/generate_gt.py."
                )
            raise FileNotFoundError(
                f"Missing BEV ground truth for sample {sample_token}: {gt_path}. "
                "Refusing to substitute an all-free target."
            )
        target = load_occupancy_target(gt_path, expected_token=sample_token)
        if target.occupancy.ndim != 2 or target.occupancy.size == 0:
            raise ValueError(f"BEV ground truth must be a non-empty 2D grid: {gt_path}")
        if (
            self.expected_bev_shape is not None
            and tuple(target.occupancy.shape) != tuple(self.expected_bev_shape)
        ):
            raise ValueError(
                f"BEV ground-truth shape mismatch at {gt_path}: got {target.occupancy.shape}, "
                f"expected {self.expected_bev_shape}."
            )
        if self.expected_grid_bounds is not None:
            expected_x, expected_y = self.expected_grid_bounds
            stored_grid = target.metadata["grid"]
            if not np.allclose(stored_grid["x_bound"], expected_x) or not np.allclose(
                stored_grid["y_bound"], expected_y
            ):
                raise ValueError(
                    f"BEV ground-truth bounds mismatch at {gt_path}: stored "
                    f"x={stored_grid['x_bound']}, y={stored_grid['y_bound']}; expected "
                    f"x={list(expected_x)}, y={list(expected_y)}."
                )
        return (
            torch.from_numpy(target.occupancy).float(),
            torch.from_numpy(target.valid_mask).float(),
            torch.from_numpy(target.labels).long(),
            target.metadata,
        )

    def _get_transform(self, translation, rotation):
        """Create 4x4 transformation matrix from translation + quaternion."""
        if Quaternion is None:
            raise RuntimeError("pyquaternion is required for nuScenes transforms.")
        T = np.eye(4)
        T[:3, :3] = Quaternion(rotation).rotation_matrix
        T[:3, 3] = translation
        return T

    def _get_ego_motion(self, sample):
        """
        Compute ego-motion from previous sample to current sample.
        Returns 4x4 transformation matrix.
        """
        if sample["prev"] == "":
            return torch.eye(4).float()

        # Current ego pose
        curr_sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        curr_pose = self.nusc.get("ego_pose", curr_sd["ego_pose_token"])
        T_curr = self._get_transform(curr_pose["translation"], curr_pose["rotation"])

        # Previous ego pose
        prev_sample = self.nusc.get("sample", sample["prev"])
        prev_sd = self.nusc.get("sample_data", prev_sample["data"]["LIDAR_TOP"])
        prev_pose = self.nusc.get("ego_pose", prev_sd["ego_pose_token"])
        T_prev = self._get_transform(prev_pose["translation"], prev_pose["rotation"])

        # T_current_ego_from_previous_ego:
        # p_current = inv(T_global_from_current) @ T_global_from_previous @ p_previous
        T_motion = previous_to_current_ego(T_prev, T_curr)

        return torch.from_numpy(T_motion).float()


def collate_fn(batch):
    """Custom collate function for the dataloader."""
    return {
        "images": torch.stack([b["images"] for b in batch]),
        "intrinsics": torch.stack([b["intrinsics"] for b in batch]),
        "extrinsics": torch.stack([b["extrinsics"] for b in batch]),
        "bev_gt": torch.stack([b["bev_gt"] for b in batch]),
        "bev_valid_mask": torch.stack([b["bev_valid_mask"] for b in batch]),
        "bev_labels": torch.stack([b["bev_labels"] for b in batch]),
        "gt_metadata": [b["gt_metadata"] for b in batch],
        "ego_motion": torch.stack([b["ego_motion"] for b in batch]),
        "sample_tokens": [b["sample_token"] for b in batch],
        "scene_tokens": [b["scene_token"] for b in batch],
        "is_first_frame": [b["is_first_frame"] for b in batch],
    }
