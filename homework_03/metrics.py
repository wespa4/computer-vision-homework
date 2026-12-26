import numpy as np
import torch
from torchvision.ops import box_iou, nms

from models import decode


IOU_THRESHOLDS = np.arange(50, 100, 5) / 100


def detections(logits, anchors, score_floor=0.005):
    logits = logits.detach().cpu()
    boxes = decode(logits[..., :2].sigmoid(), logits[..., 2:4], anchors.cpu()).clamp(0, 1)
    scores = logits[..., 4].sigmoid()
    results = []
    for image_boxes, image_scores in zip(boxes.flatten(1, 3), scores.flatten(1)):
        kept = (image_scores >= score_floor) & (image_boxes[:, 2:] > image_boxes[:, :2]).all(dim=1)
        image_boxes, image_scores = image_boxes[kept], image_scores[kept]
        indices = nms(image_boxes, image_scores, 0.45)[:100]
        results.append((image_boxes[indices], image_scores[indices]))
    return results


def precision_recall(predictions, targets, thresholds=IOU_THRESHOLDS):
    matches = []
    scores = []
    total = sum(len(boxes) for boxes in targets)
    if len(predictions) != len(targets) or total == 0:
        raise ValueError("Predictions and targets must align and include ground truth")
    for (boxes, confidence), truth in zip(predictions, targets):
        order = confidence.argsort(descending=True, stable=True)
        overlaps = box_iou(boxes[order], truth).numpy()
        scores.extend(confidence[order].tolist())
        correct = np.zeros((len(boxes), len(thresholds)), dtype=bool)
        if len(truth):
            for column, threshold in enumerate(thresholds):
                unused = np.ones(len(truth), dtype=bool)
                for index, row in enumerate(overlaps):
                    available = np.where(unused, row, -1.0)
                    best = available.argmax()
                    if available[best] >= threshold:
                        correct[index, column] = True
                        unused[best] = False
        matches.append(correct)
    order = np.argsort(-np.asarray(scores), kind="stable")
    confidence = np.asarray(scores)[order]
    true_positives = np.concatenate(matches, axis=0)[order].cumsum(axis=0)
    recall = true_positives / total
    precision = true_positives / np.arange(1, len(order) + 1)[:, None]
    return confidence, precision, recall


def average_precision(precision, recall):
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    points = np.linspace(0, 1, 101)
    aps = []
    for column in range(precision.shape[1]):
        samples = np.searchsorted(recall[:, column], points)
        values = np.append(envelope[:, column], 0)
        aps.append(values[samples].mean())
    return np.asarray(aps)


def detection_metrics(predictions, targets, threshold=None):
    scores, precision, recall = precision_recall(predictions, targets)
    ap = average_precision(precision, recall)
    if threshold is None:
        # A confidence threshold must keep all predictions with the same score.
        ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True]) if len(scores) else []
        p, r = precision[ends, 0], recall[ends, 0]
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
        threshold = float(scores[ends[f1.argmax()]]) if len(f1) and f1.max() > 0 else 1.0
    count = int((scores >= threshold).sum())
    p, r = (precision[count - 1, 0], recall[count - 1, 0]) if count else (0.0, 0.0)
    return {
        "map50": float(ap[0]), "map75": float(ap[5]), "map50_95": float(ap.mean()),
        "threshold": threshold, "precision50": float(p), "recall50": float(r),
        "f1_50": float(2 * p * r / (p + r)) if p + r else 0.0,
    }
