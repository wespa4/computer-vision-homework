import argparse
import csv
import random
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from report import write_report
from train import ACTIVATIONS, ResNet18, TinyImageNetDataset, plt, run_epoch, save_plots


FIELDS = ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy")


@dataclass(frozen=True)
class Configuration:
    channels: tuple = (64, 128, 256)
    depth: tuple = (2, 2, 2)
    activation: str = "relu"

    def model(self):
        return ResNet18(channels=self.channels, depth=self.depth, activation=self.activation)


@dataclass
class Result:
    name: str
    config: Configuration
    output: Path
    parameters: int
    history: list

    @property
    def best(self):
        return max(self.history, key=lambda row: row["val_accuracy"])


def write_rows(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_checkpoint(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def fit(name, config, args, train, val, epochs):
    output = args.output / name
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.csv"
    best_path = output / "best.pt"
    state_path = output / "training.pt"
    torch.manual_seed(args.seed)
    model = config.model()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    settings = {
        "channels": config.channels,
        "depth": config.depth,
        "activation": config.activation,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "dataset": str(args.data.resolve()),
        "epochs": epochs,
    }

    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    val_loader = DataLoader(val, batch_size=args.batch_size)
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError(f"Existing checkpoint has different settings: {state_path}")
        history = state["history"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        del state
    if name == "baseline":
        print(model)
        (output / "architecture.txt").write_text(f"{model}\n\nParameters: {parameters}\n")
    print(f"{name}: {parameters:,} parameters, {len(history)}/{epochs} epochs", flush=True)

    best_accuracy = max((row["val_accuracy"] for row in history), default=-1.0)
    for epoch in range(len(history) + 1, epochs + 1):
        generator = torch.Generator().manual_seed(args.seed + epoch - 1)
        train_loader = DataLoader(
            train, batch_size=args.batch_size, shuffle=True, generator=generator
        )
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        row = dict(zip(FIELDS, (epoch, train_loss, train_accuracy, val_loss, val_accuracy)))
        history.append(row)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(best_path, {"model": model.state_dict(), "classes": train.classes, "epoch": epoch})
        save_checkpoint(
            state_path,
            {"settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history},
        )
        write_rows(metrics_path, FIELDS, history)
        if epoch == 1 or epoch % 5 == 0:
            save_plots(history, output)
        print(
            f"{name} {epoch:02d}/{epochs}: train loss={train_loss:.4f}, accuracy={train_accuracy:.2%}; "
            f"val loss={val_loss:.4f}, accuracy={val_accuracy:.2%}",
            flush=True,
        )
    write_rows(metrics_path, FIELDS, history)
    save_plots(history, output)
    return Result(name, config, output, parameters, history)


def compare(results, output, filename, metric):
    figure, axis = plt.subplots(figsize=(8, 4))
    for result in results:
        for split, style in (("train", "--"), ("val", "-")):
            axis.plot(
                [row["epoch"] for row in result.history],
                [row[f"{split}_{metric}"] for row in result.history],
                style,
                marker=".",
                label=f"{result.name} {split}",
            )
    axis.set(xlabel="Epoch", ylabel=metric.capitalize())
    axis.legend(fontsize="small", ncol=2)
    figure.savefig(output / filename, dpi=150, bbox_inches="tight")
    plt.close(figure)


def summarize(results, output):
    fields = (
        "experiment", "channels", "blocks", "activation", "parameters", "best_epoch",
        "best_val_accuracy", "train_accuracy_at_best_epoch", "last_val_accuracy", "run_directory",
    )
    write_rows(
        output / "comparison.csv",
        fields,
        (
            dict(zip(fields, (
                result.name, "-".join(map(str, result.config.channels)),
                "-".join(map(str, result.config.depth)), result.config.activation, result.parameters,
                result.best["epoch"], result.best["val_accuracy"], result.best["train_accuracy"],
                result.history[-1]["val_accuracy"], result.output.name,
            )))
            for result in results
        ),
    )


def class_names(root, classes):
    path = root / "words.txt"
    if not path.exists():
        return classes
    labels = dict(line.split("\t", 1) for line in path.read_text().splitlines() if "\t" in line)
    return [labels.get(class_id, class_id).split(",")[0] for class_id in classes]


def evaluate(result, dataset, args):
    output = result.output
    model = result.config.model()
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["classes"] != dataset.classes or checkpoint["epoch"] != result.best["epoch"]:
        raise ValueError("Checkpoint does not match the selected epoch and class mapping")
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()
    loader = DataLoader(dataset, batch_size=args.batch_size)
    count = len(dataset.classes)
    matrix = torch.zeros(count, count, dtype=torch.long)
    predictions = []
    with torch.inference_mode():
        for images, labels in loader:
            predicted = model(images.to(args.device)).argmax(dim=1).cpu()
            matrix += torch.bincount(labels * count + predicted, minlength=count * count).reshape(count, count)
            predictions.extend(predicted.tolist())
    if matrix.sum().item() != len(dataset):
        raise ValueError("Confusion matrix does not cover the complete test split")

    names = class_names(args.data, dataset.classes)
    correct = matrix.diag()
    support = matrix.sum(1)
    precision = correct / matrix.sum(0).clamp(min=1)
    recall = correct / support.clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    fields = ("class_id", "class", "precision", "recall", "f1", "support")
    write_rows(
        output / "test_per_class.csv",
        fields,
        (dict(zip(fields, values)) for values in zip(
            dataset.classes, names, precision.tolist(), recall.tolist(), f1.tolist(), support.tolist()
        )),
    )
    accuracy = correct.sum().item() / len(dataset)
    write_rows(
        output / "test_summary.csv",
        ("checkpoint_epoch", "examples", "accuracy", "macro_f1"),
        [{
            "checkpoint_epoch": checkpoint["epoch"], "examples": len(dataset),
            "accuracy": accuracy, "macro_f1": f1.mean().item(),
        }],
    )

    figure, axis = plt.subplots(figsize=(9, 7), layout="constrained")
    heatmap = axis.imshow(matrix.numpy(), cmap="Blues")
    axis.set(
        xticks=range(count), yticks=range(count), xticklabels=names, yticklabels=names,
        xlabel="Predicted class", ylabel="True class",
    )
    axis.tick_params(axis="x", labelrotation=55)
    for actual in range(count):
        for prediction in range(count):
            value = matrix[actual, prediction].item()
            color = "white" if value > matrix.max().item() / 2 else "black"
            axis.text(prediction, actual, value, ha="center", va="center", color=color)
    figure.colorbar(heatmap)
    figure.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    indices = random.Random(args.seed).sample(range(len(dataset)), min(10, len(dataset)))
    figure, axes = plt.subplots(2, 5, figsize=(13, 6), layout="constrained")
    examples = []
    for number, (index, axis) in enumerate(zip(indices, axes.flat), 1):
        image, label = dataset[index]
        prediction = predictions[index]
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(f"True: {names[label]}\nPred: {names[prediction]}", fontsize=9)
        axis.axis("off")
        examples.append({"example": number, "true_class": names[label], "predicted_class": names[prediction]})
    for axis in list(axes.flat)[len(indices):]:
        axis.axis("off")
    write_rows(output / "example_predictions.csv", ("example", "true_class", "predicted_class"), examples)
    figure.savefig(output / "test_examples.png", dpi=150)
    plt.close(figure)
    print(f"Test: {accuracy:.2%} accuracy, {f1.mean().item():.4f} macro F1", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run all experiments for homework 1")
    parser.add_argument("--data", type=Path, default=Path("data/tiny-imagenet-200"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/hw01-submission"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--final-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.final_epochs, args.batch_size) < 1:
        parser.error("Epoch counts and batch size must be positive")

    train, val, test = (TinyImageNetDataset(args.data, split, args.seed) for split in ("train", "val", "test"))
    partitions = [{path for path, _ in split.samples} for split in (train, val, test)]
    if partitions[0] & partitions[1] or partitions[0] & partitions[2] or partitions[1] & partitions[2]:
        raise ValueError("Dataset splits overlap")

    results = []
    completed = {}

    def run(name, config, epochs):
        key = (config, epochs)
        if key in completed:
            result = replace(completed[key], name=name)
            print(f"{name}: reusing identical run {result.output.name}", flush=True)
        else:
            result = fit(name, config, args, train, val, epochs)
            completed[key] = result
        results.append(result)
        summarize(results, args.output)
        return result

    base = Configuration()
    run("baseline", base, args.epochs)
    channel_results = [
        run("channels_a", Configuration(channels=(32, 64, 128, 256), depth=(2, 2, 2, 2)), args.epochs),
        run("channels_b", base, args.epochs),
    ]
    for metric in ("loss", "accuracy"):
        compare(channel_results, args.output, f"channels_{metric}.png", metric)
    channels = max(channel_results, key=lambda result: result.best["val_accuracy"]).config
    widths = channels.channels
    if len(widths) == 3:
        # Keep the three winning widths and use the same width for the fourth stage.
        widths = (*widths, widths[-1])

    depth_results = [
        run(f"depth_{blocks}", replace(channels, channels=widths, depth=(blocks,) * 4), args.epochs)
        for blocks in (1, 2, 3)
    ]
    compare(depth_results, args.output, "depth_accuracy.png", "accuracy")
    depth = max(depth_results, key=lambda result: result.best["val_accuracy"]).config

    activations = [
        run(f"activation_{name}", replace(depth, activation=name), args.epochs)
        for name in ACTIVATIONS
    ]
    compare(activations, args.output, "activation_accuracy.png", "accuracy")
    best = max(activations, key=lambda result: result.best["val_accuracy"])
    final = run("final", best.config, args.final_epochs)
    evaluate(final, test, args)
    write_report(args.output)


if __name__ == "__main__":
    main()
