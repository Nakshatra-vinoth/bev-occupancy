import unittest

import torch

from bevocc.models.backbone import EfficientNetBackbone


class BackboneStrideTests(unittest.TestCase):
    def test_efficientnet_b4_fpn_output_stride_is_sixteen(self):
        model = EfficientNetBackbone(out_channels=8, pretrained=False).eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 3, 64, 128))
        self.assertEqual(model.output_stride, 16)
        self.assertEqual(tuple(output.shape), (1, 8, 4, 8))


if __name__ == "__main__":
    unittest.main()
