import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from datasets import MoonDataset, moon_pairs, split_moon
from models import Classifier, UNet
from training import segmentation_loss, segmentation_metrics


class HomeworkTests(unittest.TestCase):
    def test_pairing_and_mask_resize(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for kind in ("render", "ground"):
                (root / "images" / kind).mkdir(parents=True)
            mask = Image.new("L", (20, 10))
            ImageDraw.Draw(mask).rectangle((3, 2, 8, 8), fill=255)
            mask.convert("RGB").save(root / "images/render/render0001.png")
            mask.save(root / "images/ground/ground0001.png")
            dataset = MoonDataset(moon_pairs(root), training=False)
            image, target = dataset[0]
            self.assertEqual(image.shape, (3, 128, 128))
            self.assertEqual(target.shape, (1, 128, 128))
            self.assertEqual(target.unique().tolist(), [0.0, 1.0])
            render_region = image[:1] >= 0.5
            mask_region = target.bool()
            overlap = (render_region & mask_region).sum() / (render_region | mask_region).sum()
            self.assertGreater(overlap.item(), 0.97)

    def test_split_keeps_numbered_blocks_together(self):
        pairs = [(f"{index:04}", None, None) for index in range(1, 201)]
        train, val = split_moon(pairs, seed=42)
        train_groups = {(int(key) - 1) // 20 for key, *_ in train}
        val_groups = {(int(key) - 1) // 20 for key, *_ in val}
        self.assertEqual((len(train), len(val)), (160, 40))
        self.assertFalse(train_groups & val_groups)
        self.assertEqual((train, val), split_moon(pairs, seed=42))

    def test_frozen_encoder_and_parameter_limits(self):
        classifier = Classifier(10)
        self.assertLessEqual(sum(parameter.numel() for parameter in classifier.parameters()), 5_000_000)
        model = UNet(classifier.encoder, freeze_encoder=True).train()
        self.assertLessEqual(sum(parameter.numel() for parameter in model.parameters()), 2_500_000)
        inputs = torch.rand(2, 3, 128, 128)
        self.assertEqual(classifier.eval()(inputs).shape, (2, 10))
        running_mean = classifier.encoder.stages[0][1].running_mean.clone()
        logits = model(inputs)
        self.assertEqual(logits.shape, (2, 1, 128, 128))
        segmentation_loss(logits, torch.ones_like(logits)).backward()
        self.assertTrue(torch.equal(classifier.encoder.stages[0][1].running_mean, running_mean))
        self.assertTrue(all(parameter.grad is None for parameter in model.encoder.parameters()))
        self.assertIsNotNone(model.head.weight.grad)
        model.encoder.requires_grad_(True)
        model.train()
        self.assertTrue(model.encoder.training)
        segmentation_loss(model(inputs), torch.zeros_like(logits)).backward()
        self.assertIsNotNone(model.encoder.stages[0][0].weight.grad)

    def test_metrics_use_pixel_counts(self):
        metrics = segmentation_metrics((2, 1, 1, 4))
        self.assertAlmostEqual(metrics["iou"], 0.5)
        self.assertAlmostEqual(metrics["dice"], 2 / 3)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
