import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


IMAGE_SIZE = 416
GRID = 13
NUM_ANCHORS = 3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_labels(path):
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"{path}:{number} must contain a single-class YOLO label")
        x, y, width, height = map(float, fields[1:])
        if not all(math.isfinite(value) for value in (x, y, width, height)):
            raise ValueError(f"{path}:{number} has a non-finite box")
        if width <= 0 or height <= 0 or min(x - width / 2, y - height / 2) < -1e-5:
            raise ValueError(f"{path}:{number} has an invalid box")
        if max(x + width / 2, y + height / 2) > 1 + 1e-5:
            raise ValueError(f"{path}:{number} has a box outside the image")
        rows.append((x, y, width, height))
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)


def list_samples(root, split):
    folder = Path(root) / split
    valid_extensions = {".jpg", ".jpeg", ".png"}
    images = sorted(path for path in (folder / "images").iterdir() if path.suffix.lower() in valid_extensions)
    labels = {path.stem: path for path in (folder / "labels").glob("*.txt")}
    if not images or len(images) != len(labels) or {path.stem for path in images} != labels.keys():
        raise ValueError(f"Image and label names must match under {folder}")
    return [(image, read_labels(labels[image.stem])) for image in images]


def fit_anchors(samples, seed):
    sizes = np.log(np.concatenate([box[:, 2:].numpy() for _, box in samples if len(box)]))
    if len(sizes) < NUM_ANCHORS:
        raise ValueError("Too few boxes to fit anchors")
    rng = np.random.default_rng(seed)
    best_cost = math.inf
    best = None
    for _ in range(10):
        centers = sizes[rng.choice(len(sizes), NUM_ANCHORS, replace=False)]
        for _ in range(100):
            distances = ((sizes[:, None] - centers) ** 2).sum(axis=2)
            groups = distances.argmin(axis=1)
            updated = np.stack([
                sizes[groups == index].mean(axis=0) if np.any(groups == index) else sizes[distances.min(1).argmax()]
                for index in range(NUM_ANCHORS)
            ])
            if np.allclose(updated, centers):
                break
            centers = updated
        cost = ((sizes[:, None] - centers) ** 2).sum(axis=2).min(axis=1).sum()
        if cost < best_cost:
            best, best_cost = centers, cost
    anchors = np.exp(best)
    return torch.from_numpy(anchors[anchors.prod(1).argsort()]).float()


def encode(boxes, anchors, grid=GRID):
    target = torch.zeros(grid, grid, NUM_ANCHORS, 5)
    if not len(boxes):
        return target

    positions = boxes[:, :2] * grid
    cells = positions.long().clamp(max=grid - 1)
    sizes = boxes[:, 2:]
    intersection = torch.minimum(sizes[:, None], anchors).prod(dim=-1)
    size_iou = intersection / (sizes.prod(1, keepdim=True) + anchors.prod(1) - intersection)
    assigned = set()
    for candidate in size_iou.flatten().argsort(descending=True, stable=True).tolist():
        index, anchor = divmod(candidate, NUM_ANCHORS)
        if index in assigned:
            continue
        x, y = cells[index].tolist()
        slot = target[y, x, anchor]
        if slot[-1] == 0:
            slot[:2] = positions[index] - cells[index]
            slot[2:4] = (sizes[index] / anchors[anchor]).log()
            slot[4] = 1
            assigned.add(index)
    return target


def xyxy(boxes):
    centers = boxes[..., :2]
    half_size = boxes[..., 2:] / 2
    return torch.cat((centers - half_size, centers + half_size), dim=-1)


class Craters(Dataset):
    def __init__(self, samples, anchors, training=False, grid=GRID, cached=None):
        self.anchors = anchors
        self.training = training
        self.grid = grid
        self.samples = [] if cached is None else cached
        if cached is None:
            for path, boxes in samples:
                with Image.open(path) as image:
                    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
                    self.samples.append((pil_to_tensor(resized), boxes, path.name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, boxes, name = self.samples[index]
        image = image.float().div(255)
        if self.training:
            boxes = boxes.clone()
            for axis, coordinate in ((-1, 0), (-2, 1)):
                if torch.rand(()) < 0.5:
                    image = image.flip(axis)
                    boxes[:, coordinate] = 1 - boxes[:, coordinate]
            image = (image * (0.85 + 0.3 * torch.rand(()))).clamp(0, 1)
        return (image - MEAN) / STD, encode(boxes, self.anchors, self.grid), xyxy(boxes).clamp(0, 1), name


def collate(batch):
    images, targets, boxes, names = zip(*batch)
    return torch.stack(images), torch.stack(targets), boxes, names
