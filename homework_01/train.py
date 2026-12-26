import argparse
import csv
import random
from functools import partial
from pathlib import Path

import matplotlib
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor

matplotlib.use("Agg")
from matplotlib import pyplot as plt


class TinyImageNetDataset(Dataset):
    """Load ten Tiny ImageNet classes with a stratified validation split."""

    def __init__(self, root, split, seed=42):
        root = Path(root)
        self.classes = sorted((root / "wnids.txt").read_text().split())[:10]
        if len(self.classes) != 10 or len(set(self.classes)) != 10:
            raise ValueError("Expected at least ten unique class IDs in wnids.txt")
        labels = {class_id: index for index, class_id in enumerate(self.classes)}
        self.samples = []
        self.transform = ToTensor()

        if split in ("train", "val"):
            rng = random.Random(seed)
            for class_id, label in labels.items():
                images = sorted((root / "train" / class_id / "images").glob("*.JPEG"))
                if len(images) < 2:
                    raise ValueError(f"Expected at least two training images for {class_id}")
                rng.shuffle(images)
                val_count = max(1, len(images) // 10)
                selected = images[val_count:] if split == "train" else images[:val_count]
                self.samples.extend((path, label) for path in selected)
        elif split == "test":
            annotation_path = root / "val" / "val_annotations.txt"
            for line in annotation_path.read_text().splitlines():
                filename, class_id, *_ = line.split()
                if class_id in labels:
                    self.samples.append((root / "val" / "images" / filename, labels[class_id]))
        else:
            raise ValueError(f"Unknown split: {split}")

        if not self.samples:
            raise ValueError(f"No images found for the {split} split in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


ACTIVATIONS = {
    "relu": partial(nn.ReLU, inplace=True),
    "leaky_relu": partial(nn.LeakyReLU, inplace=True),
    "elu": partial(nn.ELU, inplace=True),
    "gelu": nn.GELU,
}


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, activation=ACTIVATIONS["relu"]):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            activation(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.activation = activation()

    def forward(self, inputs):
        return self.activation(self.residual(inputs) + self.shortcut(inputs))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, channels=(32, 64, 128, 320), depth=(2, 2, 2, 2), activation="relu"):
        super().__init__()
        if len(channels) != len(depth) or not channels or min(depth) < 1:
            raise ValueError("Provide a positive block count for each channel stage")
        activation = ACTIVATIONS[activation]
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            activation(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        stages = []
        in_channels = channels[0]
        for index, (out_channels, blocks) in enumerate(zip(channels, depth)):
            first = BasicBlock(in_channels, out_channels, 1 if index == 0 else 2, activation)
            extra = (BasicBlock(out_channels, out_channels, activation=activation) for _ in range(blocks - 1))
            stages.append(nn.Sequential(first, *extra))
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, inputs):
        return self.head(self.stages(self.stem(inputs)))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * labels.size(0)
            total_correct += (logits.detach().argmax(dim=1) == labels).sum()
            count += labels.size(0)
    return total_loss.item() / count, total_correct.item() / count


def save_plots(history, output):
    epochs = [row["epoch"] for row in history]
    for metric, title in (("loss", "Cross-entropy loss"), ("accuracy", "Accuracy")):
        figure, axis = plt.subplots()
        for split in ("train", "val"):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history], marker="o", label=split)
        axis.set(xlabel="Epoch", ylabel=title)
        axis.set_xticks(epochs[::max(1, len(epochs) // 10)])
        axis.legend()
        figure.savefig(output / f"{metric}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Train the Tiny ImageNet baseline")
    parser.add_argument("--data", type=Path, default=Path("data/tiny-imagenet-200"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/hw01-baseline"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    if torch.cuda.is_available():
        default_device = "cuda"
    elif torch.backends.mps.is_available():
        default_device = "mps"
    else:
        default_device = "cpu"
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    device = torch.device(args.device or default_device)
    torch.manual_seed(args.seed)
    train = TinyImageNetDataset(args.data, "train", args.seed)
    val = TinyImageNetDataset(args.data, "val", args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    model = ResNet18(num_classes=len(train.classes)).to(device)
    params = sum(parameter.numel() for parameter in model.parameters())
    print(model)
    print(f"Device: {device}. Parameters: {params:,}. Train: {len(train)}. Val: {len(val)}.")
    print(f"Classes: {', '.join(train.classes)}")
    args.output.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_accuracy = -1.0
    history = []
    fields = ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy")
    with (args.output / "metrics.csv").open("w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        log.flush()
        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
            row = dict(zip(fields, (epoch, train_loss, train_accuracy, val_loss, val_accuracy)))
            history.append(row)
            writer.writerow(row)
            log.flush()
            print(
                f"Epoch {epoch:02d}/{args.epochs}: "
                f"train loss={train_loss:.4f}, accuracy={train_accuracy:.2%}; "
                f"val loss={val_loss:.4f}, accuracy={val_accuracy:.2%}",
                flush=True,
            )
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save(
                    {"model": model.state_dict(), "classes": train.classes, "epoch": epoch},
                    args.output / "best.pt",
                )
            if epoch == 1:
                save_plots(history, args.output)
    save_plots(history, args.output)


if __name__ == "__main__":
    main()
