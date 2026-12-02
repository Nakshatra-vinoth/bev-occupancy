import unittest

import torch

torch.set_num_threads(min(4, torch.get_num_threads()))

from bevocc.models import BEVOcc
from scripts.smoke_test import run_smoke_test, synthetic_config


class ModelExecutionTests(unittest.TestCase):
    def test_offline_cpu_forward(self):
        result = run_smoke_test()
        self.assertEqual(result["prediction_shapes"], [(1, 1, 4, 8)] * 3)
        self.assertEqual(result["device"], "cpu")

    def test_two_frame_temporal_model_forward_and_gradient(self):
        torch.manual_seed(3)
        model = BEVOcc(synthetic_config(use_temporal=True)).train()
        # Backbone stride is verified separately. Use a tiny stride-16 extractor
        # here so this integration/gradient test remains lightweight on CPU.
        model.backbone = torch.nn.Sequential(
            torch.nn.AvgPool2d(kernel_size=16, stride=16),
            torch.nn.Conv2d(3, 32, kernel_size=1),
        )
        images = torch.randn(1, 2, 3, 64, 128)
        intrinsics = torch.eye(3).view(1, 1, 3, 3).repeat(1, 2, 1, 1)
        intrinsics[:, :, 0, 0] = intrinsics[:, :, 1, 1] = 80.0
        intrinsics[:, :, 0, 2], intrinsics[:, :, 1, 2] = 64.0, 32.0
        extrinsics = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
        batch = {
            "images": images,
            "intrinsics": intrinsics,
            "extrinsics": extrinsics,
            "ego_motion": torch.eye(4).unsqueeze(0),
        }
        first = model(batch)
        second = model(batch, prev_hidden=first["hidden"])
        self.assertEqual(tuple(second["hidden"].shape), (1, 16, 4, 8))
        sum(pred.mean() for pred in second["predictions"]).backward()
        gradient = model.temporal.gru.update_gate[0].weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(gradient.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
