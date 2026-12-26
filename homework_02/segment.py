import argparse
import hashlib
import random
from pathlib import Path

import torch

from datasets import MoonDataset, moon_pairs, split_moon
from models import Encoder, UNet
from report import write_report
from training import device_name, fit, plt, save_table


def save_examples(output, model, dataset, args):
    indices = random.Random(args.seed).sample(range(len(dataset)), min(4, len(dataset)))
    figure, axes = plt.subplots(len(indices), 3, figsize=(7.5, 2.4 * len(indices)), squeeze=False)
    masks, panels = plt.subplots(1, len(indices), figsize=(2.4 * len(indices), 2.8), squeeze=False)
    summary = []
    with torch.inference_mode():
        model.eval()
        for number, (row, panel, index) in enumerate(zip(axes, panels[0], indices), 1):
            image, mask = dataset[index]
            logits = model(image.unsqueeze(0).to(args.device))[0, 0].cpu()
            prediction = logits >= 0
            truth = mask.squeeze(0).bool()
            intersection = (prediction & truth).sum().item()
            union = (prediction | truth).sum().item()
            iou = intersection / union if union else 1.0
            summary.append({"example": number, "iou": iou})
            row[0].imshow(image.permute(1, 2, 0))
            row[1].imshow(prediction, cmap="gray", vmin=0, vmax=1)
            row[2].imshow(truth, cmap="gray", vmin=0, vmax=1)
            row[0].set_title(f"Render {dataset.ids[index]}")
            row[1].set_title("Prediction")
            row[2].set_title("Ground truth")
            for axis in row:
                axis.axis("off")
            panel.imshow(prediction, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            panel.set_title(f"Пример {number}\nIoU {iou:.2%}".replace(".", ","))
            panel.axis("off")
    figure.tight_layout()
    figure.savefig(output / "examples.png", dpi=150)
    plt.close(figure)
    masks.tight_layout()
    masks.savefig(output / "predicted_masks.png", dpi=150)
    plt.close(masks)
    save_table(output / "example_iou.csv", summary)


def train_variant(name, model, optimizer, train, val, args, epochs, setup):
    output = args.output / name
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"{name}: {parameters:,} parameters, {trainable:,} trainable", flush=True)
    row = fit(model, optimizer, train, val, args, output, "segmentation", epochs, setup)
    save_examples(output, model, val, args)
    return {
        "variant": name,
        "parameters": parameters,
        "trainable": trainable,
        "epoch": row["epoch"],
        "val_iou": row["val_iou"],
        "val_dice": row["val_dice"],
        "val_pixel_accuracy": row["val_pixel_accuracy"],
    }


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Compare three U-Net training regimes on MOON")
    parser.add_argument("--data", type=Path, default=Path("data/MOON_SEGMENTATION_BINARY"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/hw02"))
    parser.add_argument("--classifier", type=Path, default=Path("data/runs/hw02/classifier/best.pt"))
    parser.add_argument("--baseline-epochs", type=int, default=8)
    parser.add_argument("--frozen-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default=device_name())
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    train_pairs, val_pairs = split_moon(moon_pairs(args.data), args.seed)
    train = MoonDataset(train_pairs, training=True)
    val = MoonDataset(val_pairs, training=False)
    args.output.mkdir(parents=True, exist_ok=True)
    save_table(args.output / "moon_split.csv", [
        {"id": key, "split": split}
        for split, dataset in (("train", train), ("val", val)) for key in dataset.ids
    ])
    settings = {"data": str(args.data.resolve()), "val_ids": val.ids}

    baseline = UNet().to(args.device)
    optimizer = torch.optim.AdamW(baseline.parameters(), lr=0.001)
    results = [train_variant(
        "baseline_unet", baseline, optimizer, train, val, args, args.baseline_epochs, settings,
    )]
    save_table(args.output / "segmentation_comparison.csv", results)
    del baseline, optimizer

    torch.manual_seed(args.seed)
    encoder = Encoder()
    initial = torch.load(args.classifier, map_location="cpu", weights_only=True)
    encoder.load_state_dict({
        key.removeprefix("encoder."): value for key, value in initial["model"].items()
        if key.startswith("encoder.")
    })
    frozen = UNet(encoder, freeze_encoder=True).to(args.device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in frozen.parameters() if parameter.requires_grad], lr=0.001,
    )
    results.append(train_variant(
        "frozen_unet", frozen, optimizer, train, val, args, args.frozen_epochs,
        {**settings, "classifier_sha256": file_hash(args.classifier)},
    ))
    save_table(args.output / "segmentation_comparison.csv", results)

    frozen.encoder.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": frozen.encoder.parameters(), "lr": 0.0001},
        {"params": [*frozen.decoder.parameters(), *frozen.head.parameters()], "lr": 0.0003},
    ])
    results.append(train_variant(
        "finetuned_unet", frozen, optimizer, train, val, args, args.finetune_epochs,
        {**settings, "frozen_sha256": file_hash(args.output / "frozen_unet" / "best.pt")},
    ))
    save_table(args.output / "segmentation_comparison.csv", results)
    write_report(args.output, initial["row"], results)
    for row in results:
        print(
            f"{row['variant']}: IoU={row['val_iou']:.4f}, Dice={row['val_dice']:.4f}, "
            f"pixel accuracy={row['val_pixel_accuracy']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
