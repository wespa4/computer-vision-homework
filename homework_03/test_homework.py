import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset import GRID, encode, read_labels, xyxy
from metrics import detection_metrics, detections, precision_recall
from models import Detector, decode, detection_loss


ANCHORS = torch.tensor([[0.03, 0.04], [0.09, 0.11], [0.25, 0.28]])


class HomeworkTests(unittest.TestCase):
    def test_reads_real_boxes_and_negative_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.txt"
            path.write_text("")
            self.assertEqual(read_labels(path).shape, (0, 4))
            path.write_text("0 0.5 0.5 0.2 0.4\n")
            torch.testing.assert_close(xyxy(read_labels(path)), torch.tensor([[0.4, 0.3, 0.6, 0.7]]))
            path.write_text("0 0.1 0.5 0.4 0.4\n")
            with self.assertRaises(ValueError):
                read_labels(path)

    def test_anchor_assignment_keeps_three_boxes_in_one_cell(self):
        boxes = torch.cat((torch.full((3, 2), 0.5), ANCHORS), dim=1)
        for grid in (13, 26):
            with self.subTest(grid=grid):
                target = encode(boxes, ANCHORS, grid)
                self.assertEqual(target[..., 4].sum().item(), 3)
                decoded = decode(target[..., :2], target[..., 2:4], ANCHORS)
                torch.testing.assert_close(decoded[target[..., 4].bool()], xyxy(boxes))

    def test_ap_penalizes_duplicate_and_negative_frame_predictions(self):
        boxes = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.6, 0.6, 0.9, 0.9]])
        truth = (boxes[:1], boxes[1:], boxes[:0])
        predictions = (
            (boxes[[0, 0]], torch.tensor([0.95, 0.85])),
            (boxes[1:], torch.tensor([0.5])),
            (boxes[:1], torch.tensor([0.9])),
        )
        _, precision, recall = precision_recall(predictions, truth)
        np.testing.assert_allclose(precision[:, 0], [1, 0.5, 1 / 3, 0.5])
        np.testing.assert_allclose(recall[:, 0], [0.5, 0.5, 0.5, 1])
        result = detection_metrics(predictions, truth)
        self.assertAlmostEqual(result["map50_95"], (51 + 50 * 0.5) / 101)
        self.assertAlmostEqual(result["f1_50"], 2 / 3)

    def test_nms_and_empty_predictions(self):
        logits = torch.full((1, GRID, GRID, 3, 5), -100.0)
        targets = [torch.tensor([[0.2, 0.2, 0.4, 0.4]])]
        empty = detections(logits, ANCHORS)
        self.assertEqual(detection_metrics(empty, targets)["map50"], 0)
        logits[0, 4, 4, :2, :4] = 0
        logits[0, 4, 4, 1, 2:4] = (ANCHORS[0] / ANCHORS[1]).log()
        logits[0, 4, 4, :2, 4] = torch.tensor([4.0, 3.0])
        boxes, scores = detections(logits, ANCHORS)[0]
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(scores.item(), torch.sigmoid(torch.tensor(4.0)).item())

    def test_models_and_empty_target_loss(self):
        images = torch.zeros(1, 3, 416, 416)
        for kind, grid in (("scratch", 13), ("resnet18", 13), ("resnet18_stride16", 26)):
            with self.subTest(model=kind):
                with torch.inference_mode():
                    shape = Detector(kind).eval()(images).shape
                self.assertEqual(shape, (1, grid, grid, 3, 5))
        logits = torch.zeros(1, GRID, GRID, 3, 5, requires_grad=True)
        loss = detection_loss(logits, torch.zeros_like(logits), ANCHORS)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())


if __name__ == "__main__":
    unittest.main()
