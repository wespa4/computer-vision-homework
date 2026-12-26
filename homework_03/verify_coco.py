import argparse
import csv
import math
from pathlib import Path

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader

from dataset import Craters, collate, list_samples
from metrics import detections
from models import Detector
from train import save_table


def coco_predictions(model, loader, anchors, images):
    results = []
    with torch.inference_mode():
        for inputs, _, _, names in loader:
            for name, (boxes, scores) in zip(names, detections(model(inputs), anchors)):
                image = images[name]
                width, height = image["width"], image["height"]
                for (left, top, right, bottom), score in zip(boxes.tolist(), scores.tolist()):
                    results.append({
                        "image_id": image["id"],
                        "category_id": 1,
                        "bbox": [left * width, top * height, (right - left) * width, (bottom - top) * height],
                        "score": score,
                    })
    return results


def main():
    parser = argparse.ArgumentParser(description="Cross-check the test AP with the COCO evaluator")
    parser.add_argument("--data", type=Path, default=Path("data/craters"))
    parser.add_argument("--run", type=Path, default=Path("data/runs/hw03"))
    args = parser.parse_args()
    truth = COCO(str(args.run / "annotations/test/coco.json"))
    images = {entry["file_name"]: entry for entry in truth.dataset["images"]}
    samples = list_samples(args.data, "test")
    if images.keys() != {path.name for path, _ in samples}:
        raise ValueError("COCO annotations must match the test image list")
    with (args.run / "comparison.csv").open(newline="") as stream:
        results = list(csv.DictReader(stream))
    verified = []
    for row in results:
        kind = row["model"]
        checkpoint = torch.load(args.run / kind / "best.pt", map_location="cpu", weights_only=True)
        anchors = torch.tensor(checkpoint["config"]["anchors"])
        model = Detector(kind)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        dataset = Craters(samples, anchors, grid=26 if kind.endswith("stride16") else 13)
        loader = DataLoader(dataset, batch_size=4, collate_fn=collate)
        predictions = coco_predictions(model, loader, anchors, images)
        if predictions:
            evaluator = COCOeval(truth, truth.loadRes(predictions), "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            values = evaluator.stats[:6].tolist()
        else:
            values = [0.0] * 6
        metrics = dict(zip(("map50_95", "map50", "map75", "ap_small", "ap_medium", "ap_large"), values))
        for metric in ("map50_95", "map50", "map75"):
            if not math.isclose(metrics[metric], float(row[metric]), abs_tol=0.0005):
                raise ValueError(f"{kind}: {metric} differs from COCOeval, {row[metric]} vs {metrics[metric]}")
        verified.append({"model": kind, **metrics})
    save_table(args.run / "coco_check.csv", verified)


if __name__ == "__main__":
    main()
