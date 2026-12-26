import csv

import matplotlib
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def segmentation_loss(logits, targets):
    probabilities = logits.sigmoid()
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    area = (probabilities + targets).sum(dim=(1, 2, 3))
    dice_loss = 1 - ((2 * intersection + 1) / (area + 1)).mean()
    return 0.5 * (F.binary_cross_entropy_with_logits(logits, targets) + dice_loss)


def segmentation_metrics(counts):
    true_positive, false_positive, false_negative, true_negative = counts
    union = true_positive + false_positive + false_negative
    dice_total = true_positive + union
    pixels = union + true_negative
    return {
        "iou": true_positive / union if union else 1.0,
        "dice": 2 * true_positive / dice_total if dice_total else 1.0,
        "pixel_accuracy": (true_positive + true_negative) / pixels,
    }


def run_epoch(model, loader, device, task, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    counts = torch.zeros(4, device=device)
    examples = 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if task == "classification":
                loss = F.cross_entropy(logits, targets)
                correct += (logits.detach().argmax(dim=1) == targets).sum()
            else:
                loss = segmentation_loss(logits, targets)
                predicted = logits.detach() >= 0
                truth = targets.bool()
                counts += torch.stack((
                    (predicted & truth).sum(), (predicted & ~truth).sum(),
                    (~predicted & truth).sum(), (~predicted & ~truth).sum(),
                ))
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * targets.size(0)
            examples += targets.size(0)
    metrics = {"loss": total_loss.item() / examples}
    if task == "classification":
        metrics["accuracy"] = correct.item() / examples
    else:
        metrics.update(segmentation_metrics(counts.tolist()))
    return metrics


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def save_table(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def save_curves(output, history):
    for metric in (key.removeprefix("val_") for key in history[0] if key.startswith("val_")):
        figure, axis = plt.subplots(layout="constrained")
        for split in ("train", "val"):
            axis.plot(
                [row["epoch"] for row in history],
                [row[f"{split}_{metric}"] for row in history],
                marker="o", label=split,
            )
        axis.set(xlabel="Epoch", ylabel=metric.replace("_", " ").capitalize())
        axis.legend()
        figure.savefig(output / f"{metric}.png", dpi=150)
        plt.close(figure)


def fit(model, optimizer, train, val, args, output, task, epochs, setup):
    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "training.pt"
    best_path = output / "best.pt"
    device = torch.device(args.device)
    validation = DataLoader(val, batch_size=args.batch_size)
    config = {"setup": setup, "seed": args.seed, "batch_size": args.batch_size, "epochs": epochs}
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"{state_path} was created with different settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    metric = "val_accuracy" if task == "classification" else "val_iou"
    best_score = max((row[metric] for row in history), default=-1.0)
    print(f"{output.name}: {len(train)} train, {len(val)} val, {len(history)}/{epochs} epochs", flush=True)

    for index in range(len(history), epochs):
        epoch = index + 1
        torch.manual_seed(args.seed + index)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
        train_metrics = run_epoch(model, loader, device, task, optimizer)
        val_metrics = run_epoch(model, validation, device, task)
        row = {"epoch": epoch}
        for split, results in (("train", train_metrics), ("val", val_metrics)):
            row.update({f"{split}_{key}": value for key, value in results.items()})
        history.append(row)
        if row[metric] > best_score:
            best_score = row[metric]
            checkpoint(best_path, {"model": model.state_dict(), "row": row, "config": config})
        checkpoint(state_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history, "config": config,
        })
        save_table(output / "metrics.csv", history)
        print(
            f"{output.name} {epoch:02d}/{epochs}: "
            + ", ".join(f"{key}={value:.4f}" for key, value in row.items() if key != "epoch"),
            flush=True,
        )
        if epoch == 1 or epoch % 5 == 0:
            save_curves(output, history)

    save_table(output / "metrics.csv", history)
    save_curves(output, history)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    if best["row"] != max(history, key=lambda row: row[metric]):
        raise ValueError(f"Best checkpoint is inconsistent with metrics in {output}")
    model.load_state_dict(best["model"])
    verified = run_epoch(model, validation, device, task)
    for name, value in verified.items():
        if abs(value - best["row"][f"val_{name}"]) > 1e-5:
            raise ValueError(f"Checkpoint validation mismatch for {name} in {output}")
    return best["row"]
