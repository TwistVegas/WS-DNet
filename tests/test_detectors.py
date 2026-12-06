"""Check the single-class architectures used for the wheat spike experiments."""

import unittest

import torch

from ultralytics import YOLO
from ultralytics.utils import ROOT


class DetectorTest(unittest.TestCase):
    def test_wheat_detectors(self):
        cases = [
            ("wsdnet", (4, 8, 16), 1_866_083),
            ("yolo11n", (8, 16, 32), 2_590_035),
        ]
        height, width = 96, 128
        image = torch.zeros(1, 3, height, width)
        for name, strides, parameters in cases:
            with self.subTest(model=name), torch.inference_mode():
                model = YOLO(ROOT / "cfg" / "models" / "11" / f"{name}.yaml").model.eval()
                self.assertEqual(model.model[-1].nc, 1)
                self.assertEqual(tuple(model.stride.tolist()), strides)
                self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)
                predictions, _ = model(image)
                locations = sum((height // stride) * (width // stride) for stride in strides)
                self.assertEqual(tuple(predictions.shape), (1, 5, locations))
                self.assertTrue(torch.isfinite(predictions).all().item())


if __name__ == "__main__":
    unittest.main()
