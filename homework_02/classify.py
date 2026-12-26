import argparse
from pathlib import Path

import torch

from datasets import TinyImageNet128
from models import Classifier
from training import device_name, fit


def main():
    parser = argparse.ArgumentParser(description="Train the 128×128 Tiny ImageNet classifier")
    parser.add_argument("--data", type=Path, default=Path("data/tiny-imagenet-200"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/hw02/classifier"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default=device_name())
    args = parser.parse_args()
    train = TinyImageNet128(args.data, True, args.seed)
    val = TinyImageNet128(args.data, False, args.seed)
    torch.manual_seed(args.seed)
    model = Classifier(len(train.classes)).to(args.device)
    print(f"Classifier parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = fit(
        model, optimizer, train, val, args, args.output, "classification", args.epochs,
        {"data": str(args.data.resolve()), "classes": train.classes},
    )
    print(f"Verified epoch {best['epoch']}: validation accuracy={best['val_accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    main()
