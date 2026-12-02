import math
import unittest

import torch

from bevocc.models.temporal_fusion import TemporalFusion, TemporalSequenceState


class TemporalWarpTests(unittest.TestCase):
    def setUp(self):
        self.module = TemporalFusion(
            bev_dim=3, hidden_dim=2,
            x_bound=(-3.0, 3.0, 1.0), y_bound=(-2.0, 2.0, 1.0),
        )

    def test_identity_warp_is_identity_on_asymmetric_grid(self):
        feature = torch.randn(2, 2, 4, 6)
        identity = torch.eye(4).repeat(2, 1, 1)
        warped = self.module.warp_bev(feature, identity)
        torch.testing.assert_close(warped, feature, atol=1e-6, rtol=1e-6)

    def test_positive_x_translation_moves_feature_right(self):
        feature = torch.zeros(1, 2, 4, 6)
        feature[0, 0, 1, 2] = 1.0
        transform = torch.eye(4).unsqueeze(0)
        transform[:, 0, 3] = 1.0  # current point = previous point + 1m x
        warped = self.module.warp_bev(feature, transform)
        self.assertEqual(torch.nonzero(warped[0, 0] > 0.99).tolist(), [[1, 3]])

    def test_positive_ninety_degree_rotation(self):
        feature = torch.zeros(1, 2, 4, 6)
        # Previous point center at x=1.5,y=0.5 rotates to x=-0.5,y=1.5.
        feature[0, 0, 2, 4] = 1.0
        transform = torch.eye(4).unsqueeze(0)
        angle = math.pi / 2
        transform[:, 0, 0] = math.cos(angle)
        transform[:, 0, 1] = -math.sin(angle)
        transform[:, 1, 0] = math.sin(angle)
        transform[:, 1, 1] = math.cos(angle)
        warped = self.module.warp_bev(feature, transform)
        self.assertEqual(torch.nonzero(warped[0, 0] > 0.99).tolist(), [[3, 2]])

    def test_projected_channels_match_gru_and_receive_gradients(self):
        current = torch.randn(1, 3, 4, 6, requires_grad=True)
        previous = torch.randn(1, 2, 4, 6, requires_grad=True)
        output = self.module(current, previous, torch.eye(4).unsqueeze(0))
        self.assertEqual(tuple(output.shape), (1, 2, 4, 6))
        output.square().mean().backward()
        self.assertIsNotNone(self.module.input_proj.weight.grad)
        self.assertGreater(self.module.gru.reset_gate[0].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(previous.grad)


class TemporalSequenceStateTests(unittest.TestCase):
    def test_scene_boundary_resets_hidden(self):
        state = TemporalSequenceState()
        self.assertIsNone(state.previous(["scene-a"], [True]))
        hidden = torch.ones(1, 2, 4, 6, requires_grad=True)
        state.update(hidden)
        self.assertFalse(state.hidden.requires_grad)
        self.assertIs(state.previous(["scene-a"], [False]), state.hidden)
        self.assertIsNone(state.previous(["scene-b"], [False]))

    def test_batch_greater_than_one_is_rejected(self):
        state = TemporalSequenceState()
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            state.previous(["a", "b"], [True, True])


if __name__ == "__main__":
    unittest.main()
