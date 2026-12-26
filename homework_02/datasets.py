import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class TinyImageNet128(Dataset):
    def __init__(self, root, training, seed, num_classes=10):
        root = Path(root)
        self.classes = sorted((root / "wnids.txt").read_text().split())[:num_classes]
        if len(set(self.classes)) != num_classes or num_classes < 2:
            raise ValueError(f"Expected {num_classes} distinct class IDs")
        rng = random.Random(seed)
        self.samples = []
        for label, class_id in enumerate(self.classes):
            files = sorted((root / "train" / class_id / "images").glob("*.JPEG"))
            if len(files) < 2:
                raise ValueError(f"Not enough images for class {class_id}")
            rng.shuffle(files)
            val_count = max(1, round(0.1 * len(files)))
            selected = files[val_count:] if training else files[:val_count]
            self.samples.extend((path, label) for path in selected)

        augmentation = [
            transforms.RandomCrop(64, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        ] if training else []
        self.transform = transforms.Compose([
            *augmentation,
            transforms.Resize((128, 128), antialias=True),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def moon_pairs(root):
    root = Path(root) / "images"
    renders = {path.stem.removeprefix("render"): path for path in (root / "render").glob("render*.png")}
    masks = {path.stem.removeprefix("ground"): path for path in (root / "ground").glob("ground*.png")}
    if not renders or renders.keys() != masks.keys() or not all(key.isdecimal() for key in renders):
        raise ValueError(f"Expected matching numbered render and ground PNGs under {root}")
    return [(key, renders[key], masks[key]) for key in sorted(renders, key=int)]


def split_moon(pairs, seed):
    # Keep short runs of neighboring render IDs in the same partition.
    groups = sorted({(int(key) - 1) // 20 for key, *_ in pairs})
    if len(groups) < 2:
        raise ValueError("Need at least two blocks of render IDs")
    val_groups = set(random.Random(seed).sample(groups, max(1, round(0.2 * len(groups)))))
    train, val = [], []
    for pair in pairs:
        (val if (int(pair[0]) - 1) // 20 in val_groups else train).append(pair)
    return train, val


class MoonDataset(Dataset):
    def __init__(self, pairs, training):
        self.training = training
        self.ids = [key for key, *_ in pairs]
        self.samples = []
        to_tensor = transforms.PILToTensor()
        for key, render, ground in pairs:
            with Image.open(render) as image, Image.open(ground) as mask:
                if image.size != mask.size:
                    raise ValueError(f"Render and mask dimensions differ for {key}")
                image = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
                mask = mask.convert("L").resize((128, 128), Image.Resampling.NEAREST)
                self.samples.append((to_tensor(image), to_tensor(mask) >= 128))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, mask = self.samples[index]
        if self.training:
            for axis in (-1, -2):
                if torch.rand(()) < 0.5:
                    image, mask = image.flip(axis), mask.flip(axis)
        return image.float().div(255), mask.float()
