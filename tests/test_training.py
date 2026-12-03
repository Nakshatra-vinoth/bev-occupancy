"""Regression tests for Phase 3 training controls and reproducibility helpers."""

import unittest

import torch
from torch import nn

from bevocc.experiment import deterministic_subset_indices
from train import build_optimizer, freeze_batch_norm_statistics


class TrainingControlTests(unittest.TestCase):
    def test_optimizer_respects_explicit_backbone_multiplier(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Linear(2, 2)
                self.head = nn.Linear(2, 1)

        optimizer = build_optimizer(Toy(), {
            "optimizer": "adamw", "lr": 1e-3,
            "backbone_lr_multiplier": 0.25, "weight_decay": 0.0,
        })
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [2.5e-4, 1e-3])

    def test_frozen_batch_norm_keeps_affine_parameters_trainable(self):
        bn = nn.BatchNorm2d(4)
        bn.train()
        freeze_batch_norm_statistics(bn)
        self.assertFalse(bn.training)
        self.assertTrue(bn.weight.requires_grad)
        self.assertTrue(bn.bias.requires_grad)

    def test_deterministic_subset_is_stable_and_sorted(self):
        first = deterministic_subset_indices(100, 12, 2026)
        second = deterministic_subset_indices(100, 12, 2026)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(set(first)), 12)


if __name__ == "__main__":
    unittest.main()
