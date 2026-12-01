import importlib
import unittest


class ImportTests(unittest.TestCase):
    def test_core_modules_import(self):
        for name in (
            "bevocc", "bevocc.config", "bevocc.losses", "bevocc.metrics",
            "bevocc.models.backbone", "bevocc.models.bev_transform",
            "bevocc.models.bev_encoder", "bevocc.models.bevocc",
            "bevocc.data.nuscenes_dataset", "train", "evaluate", "inference",
            "scripts.generate_gt", "scripts.smoke_test",
        ):
            with self.subTest(module=name):
                self.assertIsNotNone(importlib.import_module(name))


if __name__ == "__main__":
    unittest.main()
