import copy
import unittest
from pathlib import Path

from bevocc.config import ConfigError, bev_grid_shape, load_config, validate_config


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "configs" / "bevocc_efficientb4.py"
        cls.config = load_config(path)

    def test_main_config_is_valid(self):
        self.assertEqual(bev_grid_shape(self.config), (200, 200))
        self.assertFalse(self.config["model"]["backbone_pretrained"])

    def test_missing_key_has_actionable_error(self):
        broken = copy.deepcopy(self.config)
        del broken["model"]["depth_channels"]
        with self.assertRaisesRegex(ConfigError, "config.model.depth_channels"):
            validate_config(broken)

    def test_invalid_bound_is_rejected(self):
        broken = copy.deepcopy(self.config)
        broken["model"]["bev_x_bound"] = [-50.0, 50.0, 0.3]
        with self.assertRaisesRegex(ConfigError, "exactly divisible"):
            validate_config(broken)

    def test_temporal_mode_requires_single_sequence_stream(self):
        temporal = copy.deepcopy(self.config)
        temporal["model"]["use_temporal"] = True
        with self.assertRaisesRegex(ConfigError, "batch_size=1"):
            validate_config(temporal)
        temporal["training"]["batch_size"] = 1
        self.assertTrue(validate_config(temporal)["model"]["use_temporal"])

    def test_multisweep_supervision_is_rejected(self):
        broken = copy.deepcopy(self.config)
        broken["data"]["num_sweeps"] = 2
        with self.assertRaisesRegex(ConfigError, "dynamic-object compensation"):
            validate_config(broken)

    def test_batch_norm_policy_must_be_boolean(self):
        broken = copy.deepcopy(self.config)
        broken["training"]["freeze_batch_norm"] = "yes"
        with self.assertRaisesRegex(ConfigError, "freeze_batch_norm"):
            validate_config(broken)

    def test_phase3_gpu_config_is_full_mini_schedule(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "bevocc_phase3_mini_gpu.py"
        config = load_config(path)
        self.assertEqual(config["data"]["version"], "v1.0-mini")
        self.assertEqual(config["training"]["epochs"], 24)
        self.assertEqual(config["training"]["batch_size"], 2)
        self.assertEqual(config["training"]["accumulation_steps"], 2)
        self.assertTrue(config["training"]["use_amp"])
        self.assertFalse(config["model"]["use_temporal"])


if __name__ == "__main__":
    unittest.main()
