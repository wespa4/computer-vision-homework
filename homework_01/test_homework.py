import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import ACTIVATIONS, ResNet18, TinyImageNetDataset, run_epoch


class HomeworkTests(unittest.TestCase):
    def test_splits_are_disjoint_and_share_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            classes = [f"n{index:08d}" for index in range(11)]
            (root / "wnids.txt").write_text("\n".join(reversed(classes)))
            (root / "val" / "images").mkdir(parents=True)
            annotations = []
            for class_id in classes:
                images = root / "train" / class_id / "images"
                images.mkdir(parents=True)
                for index in range(3):
                    Image.new("L", (64, 64), index).save(images / f"{index}.JPEG")
                filename = f"{class_id}.JPEG"
                Image.new("RGB", (64, 64)).save(root / "val" / "images" / filename)
                annotations.append(f"{filename}\t{class_id}\t0\t0\t63\t63")
            (root / "val" / "val_annotations.txt").write_text("\n".join(annotations))

            train, val, test = (TinyImageNetDataset(root, split) for split in ("train", "val", "test"))
            self.assertEqual([len(train), len(val), len(test)], [20, 10, 10])
            self.assertEqual(train.classes, val.classes)
            self.assertEqual(train.classes, test.classes)
            self.assertEqual(train.classes, classes[:10])
            self.assertEqual(val.samples, TinyImageNetDataset(root, "val").samples)
            self.assertFalse({path for path, _ in train.samples} & {path for path, _ in val.samples})
            image, label = train[0]
            self.assertEqual(image.shape, (3, 64, 64))
            self.assertEqual(label, 0)

    def test_model_shapes_and_baseline_parameter_budget(self):
        images = torch.zeros(2, 3, 64, 64)
        baseline = ResNet18()
        self.assertLessEqual(sum(parameter.numel() for parameter in baseline.parameters()), 5_000_000)
        with torch.inference_mode():
            self.assertEqual(baseline.eval()(images).shape, (2, 10))
            for blocks in (1, 2, 3):
                with self.subTest(blocks=blocks):
                    model = ResNet18(channels=(64, 128, 256, 256), depth=(blocks,) * 4)
                    self.assertEqual([len(stage) for stage in model.stages], [blocks] * 4)
                    self.assertEqual(model.eval()(images).shape, (2, 10))
            for activation in ACTIVATIONS:
                with self.subTest(activation=activation):
                    model = ResNet18(channels=(32, 64, 128), depth=(1, 2, 3), activation=activation)
                    self.assertEqual(model.eval()(images).shape, (2, 10))

    def test_epoch_metrics_weight_each_example_equally(self):
        logits = torch.tensor([[5.0, -1.0], [1.0, 0.0], [-4.0, 4.0]])
        labels = torch.tensor([0, 1, 1])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        criterion = nn.CrossEntropyLoss()
        loss, accuracy = run_epoch(nn.Identity(), loader, criterion, torch.device("cpu"))
        self.assertAlmostEqual(loss, criterion(logits, labels).item(), places=6)
        self.assertAlmostEqual(accuracy, 2 / 3)


if __name__ == "__main__":
    unittest.main()
