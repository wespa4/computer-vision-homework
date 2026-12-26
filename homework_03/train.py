import argparse
import csv
import hashlib
import random
from pathlib import Path

import matplotlib
import torch
from matplotlib import patches
from torch.utils.data import DataLoader

from dataset import Craters, GRID, MEAN, STD, collate, encode, fit_anchors, list_samples
from metrics import detection_metrics, detections, precision_recall
from models import Detector, detection_loss

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def save_table(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def checkpoint(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def epoch_step(model, loader, anchors, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_total = torch.zeros((), device=device)
    count = 0
    predictions, targets = [], []
    with torch.set_grad_enabled(training):
        for images, encoded, boxes, _ in loader:
            images, encoded = images.to(device), encoded.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = detection_loss(logits, encoded, anchors)
            if training:
                loss.backward()
                optimizer.step()
            else:
                predictions.extend(detections(logits, anchors))
                targets.extend(boxes)
            loss_total += loss.detach() * len(images)
            count += len(images)
    loss = loss_total.item() / count
    if not torch.isfinite(loss_total).item():
        raise ValueError("Encountered a non-finite detection loss")
    return loss, predictions, targets


def history_plots(output, history):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, keys, label in (
        (axes[0], ("train_loss", "val_loss"), "Loss"),
        (axes[1], ("val_map50", "val_map50_95"), "Validation mAP"),
    ):
        for key in keys:
            axis.plot([row["epoch"] for row in history], [row[key] for row in history], "o-", label=key)
        axis.set(xlabel="Epoch", ylabel=label)
        axis.legend()
    figure.savefig(output / "training.png", dpi=150)
    plt.close(figure)


def fit(kind, epochs, train, val_loader, anchors, args):
    torch.manual_seed(args.seed)
    output = args.output / kind
    output.mkdir(parents=True, exist_ok=True)
    pretrained = args.weights if kind != "scratch" else None
    if pretrained is not None and not hashlib.sha256(pretrained.read_bytes()).hexdigest().startswith("f37072fd"):
        raise ValueError("ResNet18 weights do not match the official torchvision checkpoint")
    model = Detector(kind, pretrained).to(args.device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 0.00015 if pretrained else 0.001},
        {"params": model.head.parameters(), "lr": 0.001},
    ], weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00001)
    config = {
        "data": str(args.data.resolve()), "epochs": epochs, "batch_size": args.batch_size,
        "anchors": anchors.cpu().tolist(), "seed": args.seed, "kind": kind,
    }
    state_path = output / "training.pt"
    best_path = output / "best.pt"
    history = []
    if state_path.exists():
        saved = torch.load(state_path, weights_only=True, map_location="cpu")
        if saved["config"] != config:
            raise ValueError(f"{state_path} uses different training settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        del saved
    print(f"{kind}: {sum(p.numel() for p in model.parameters()):,} parameters, {len(history)}/{epochs} epochs", flush=True)
    best_score = max((row["val_map50_95"] for row in history), default=-1.0)

    for index in range(len(history), epochs):
        torch.manual_seed(args.seed + index)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        train_loss, _, _ = epoch_step(model, loader, anchors, args.device, optimizer)
        val_loss, predictions, targets = epoch_step(model, val_loader, anchors, args.device)
        metrics = detection_metrics(predictions, targets)
        row = {"epoch": index + 1, "train_loss": train_loss, "val_loss": val_loss}
        row.update({f"val_{key}": value for key, value in metrics.items()})
        history.append(row)
        if metrics["map50_95"] > best_score:
            best_score = metrics["map50_95"]
            checkpoint(best_path, {"model": model.state_dict(), "row": row, "config": config})
        scheduler.step()
        checkpoint(state_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "history": history, "config": config,
        })
        save_table(output / "metrics.csv", history)
        print(
            f"{kind} {row['epoch']:02d}/{epochs}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, "
            f"val AP50={metrics['map50']:.2%}, val AP50–95={metrics['map50_95']:.2%}",
            flush=True,
        )
        if row["epoch"] == 1 or row["epoch"] % 5 == 0:
            history_plots(output, history)
    save_table(output / "metrics.csv", history)
    history_plots(output, history)
    saved = torch.load(best_path, weights_only=True, map_location="cpu")
    if saved["row"] != max(history, key=lambda row: row["val_map50_95"]):
        raise ValueError(f"Checkpoint does not match the best validation epoch: {best_path}")
    model.load_state_dict(saved["model"])
    _, predictions, targets = epoch_step(model, val_loader, anchors, args.device)
    actual = detection_metrics(predictions, targets, saved["row"]["val_threshold"])
    for metric in ("map50", "map50_95"):
        if abs(actual[metric] - saved["row"][f"val_{metric}"]) > 0.001:
            raise ValueError(f"Re-loaded {kind} checkpoint failed to reproduce validation {metric}")
    return model, saved["row"]


def save_example_grid(path, dataset, predictions, threshold, seed):
    indices = random.Random(seed).sample(range(len(dataset)), min(4, len(dataset)))
    figure, axes = plt.subplots(len(indices), 2, figsize=(8, 3.8 * len(indices)), squeeze=False, layout="constrained")
    for index, row in zip(indices, axes):
        image, _, truth, name = dataset[index]
        boxes, scores = predictions[index]
        for axis, kind, regions, color in zip(row, ("Ground truth", "Prediction"), (truth, boxes[scores >= threshold]), ("cyan", "yellow")):
            axis.imshow(((image * STD + MEAN).clamp(0, 1)).permute(1, 2, 0), extent=(0, 1, 1, 0))
            for x1, y1, x2, y2 in regions.tolist():
                axis.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1))
            axis.set_title(f"{kind} · {name[:25]}")
            axis.axis("off")
    figure.savefig(path, dpi=120)
    plt.close(figure)


def write_report(output, rows, audit, anchors):
    names = {
        "scratch": "YOLO с нуля, 13×13",
        "resnet18": "ImageNet-ResNet18, 13×13",
        "resnet18_stride16": "ImageNet-ResNet18, 26×26",
    }
    def percent(value):
        return f"{value:.2%}".replace(".", ",")

    train, val, test = audit
    report = [
        "# ДЗ 3. Детекция кратеров", "",
        f"В архиве {train['images']} кадров для обучения, {val['images']} для валидации и {test['images']} для теста. "
        "Кадры приведены к 416×416. Размеры трёх anchors рассчитаны по обучающей разметке.",
        "",
        "Эпохи выбраны по mAP50–95 на валидации. Для precision и recall использован порог уверенности, "
        "при котором на валидации получился максимальный F1 при IoU 0,50. Затем этот порог применён на тесте.",
        "",
        "| Модель | Лучшая эпоха | Val mAP50–95 | Test AP50 | Test AP75 | Test mAP50–95 | Test Precision | Test Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report.append(
            f"| {names[row['model']]} | {row['best_epoch']} | {percent(row['val_map50_95'])} | "
            f"{percent(row['map50'])} | {percent(row['map75'])} | {percent(row['map50_95'])} | "
            f"{percent(row['precision50'])} | {percent(row['recall50'])} |"
        )
    scratch, transfer = rows[:2]
    anchor_sizes = ", ".join(f"{w:.3f}×{h:.3f}".replace(".", ",") for w, h in anchors.tolist())
    report.extend(["", f"Нормализованные размеры anchors — {anchor_sizes}."])
    if train["assigned"] == train["boxes"]:
        report.append(f"Все {train['boxes']} обучающих боксов получили отдельные anchors в своих ячейках сетки 13×13.")
    else:
        report.append(f"В сетке 13×13 удалось назначить anchors {train['assigned']} из {train['boxes']} обучающих боксов.")
    report.extend([
        "", "## Итоги", "",
        f"На сетке 13×13 предобученная ResNet18 набрала {percent(transfer['map50_95'])} mAP50–95 на тесте. "
        f"У модели с нуля получилось {percent(scratch['map50_95'])}. "
        f"Первый запуск с ResNet18 длился {transfer['epochs']} эпох, запуск с нуля — {scratch['epochs']}.", "",
    ])
    if len(rows) > 2:
        refined = rows[2]
        report.extend([
            f"У моделей с сеткой 13×13 предсказанные рамки часто расходились с разметкой. В дополнительном запуске взяты "
            f"признаки из `layer3` ResNet18 с сеткой 26×26. За {refined['epochs']} эпох "
            f"этот вариант дошёл до {percent(refined['val_map50_95'])} mAP50–95 на валидации. "
            f"На тесте AP50 составил {percent(refined['map50'])}, а при более строгом IoU 0,75 "
            f"AP снизился до {percent(refined['map75'])}.", "",
        ])
    coco_path = output / "coco_check.csv"
    if coco_path.is_file():
        with coco_path.open(newline="") as stream:
            checked = {row["model"]: row for row in csv.DictReader(stream)}
        if checked.keys() == {row["model"] for row in rows} and all(
            abs(float(checked[row["model"]]["map50_95"]) - row["map50_95"]) <= 0.0005 for row in rows
        ):
            winner = max(rows, key=lambda row: row["map50_95"])
            scores = checked[winner["model"]]
            report.extend([
                "Независимый расчёт COCOeval подтвердил AP. У лучшего детектора AP50–95 "
                f"для мелких кратеров составил {percent(float(scores['ap_small']))}, "
                f"для средних — {percent(float(scores['ap_medium']))}, "
                f"для крупных — {percent(float(scores['ap_large']))}. "
                "Мелкие кратеры оказались самой трудной группой. [Таблица проверки](coco_check.csv)", "",
            ])
    for row in rows:
        kind = row["model"]
        report.append(f"- [График обучения: {names[kind]}]({kind}/training.png)")
    report.append("- [Сравнение Precision–Recall на тесте](test_precision_recall.png)")
    for row in rows:
        kind = row["model"]
        report.append(f"- [Примеры детекции: {names[kind]}]({kind}/test_examples.png)")
    (output / "report.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate two crater detectors")
    parser.add_argument("--data", type=Path, default=Path("data/craters"))
    parser.add_argument("--weights", type=Path, default=Path("data/resnet18-f37072fd.pth"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/hw03"))
    parser.add_argument("--scratch-epochs", type=int, default=10)
    parser.add_argument("--resnet-epochs", type=int, default=20)
    parser.add_argument("--stride16-epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    default_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default=default_device)
    args = parser.parse_args()
    if min(args.scratch_epochs, args.resnet_epochs, args.batch_size) < 1 or args.stride16_epochs < 0:
        parser.error("Epoch counts and batch size must be positive; stride16 may be zero to skip it")

    samples = {split: list_samples(args.data, split) for split in ("train", "valid", "test")}
    anchors = fit_anchors(samples["train"], args.seed)
    audit = [
        {"split": split, "images": len(items), "boxes": sum(len(boxes) for _, boxes in items),
         "assigned": sum(int(encode(boxes, anchors)[..., 4].sum()) for _, boxes in items)}
        for split, items in samples.items()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    save_table(args.output / "dataset_summary.csv", audit)
    train = Craters(samples["train"], anchors, training=True)
    val = Craters(samples["valid"], anchors)
    test = Craters(samples["test"], anchors)
    device_anchors = anchors.to(args.device)
    choices = [("scratch", args.scratch_epochs, GRID), ("resnet18", args.resnet_epochs, GRID)]
    if args.stride16_epochs:
        choices.append(("resnet18_stride16", args.stride16_epochs, GRID * 2))
    models = []
    for kind, epochs, grid in choices:
        training_data = Craters(None, anchors, training=True, grid=grid, cached=train.samples)
        validation_data = Craters(None, anchors, grid=grid, cached=val.samples)
        validation_loader = DataLoader(validation_data, batch_size=args.batch_size, collate_fn=collate)
        model, selected = fit(kind, epochs, training_data, validation_loader, device_anchors, args)
        models.append((kind, epochs, grid, model, selected))

    results = []
    figure, axis = plt.subplots(layout="constrained")
    for kind, epochs, grid, model, selected in models:
        test_data = Craters(None, anchors, grid=grid, cached=test.samples)
        test_loader = DataLoader(test_data, batch_size=args.batch_size, collate_fn=collate)
        _, predictions, targets = epoch_step(model, test_loader, device_anchors, args.device)
        metrics = detection_metrics(predictions, targets, selected["val_threshold"])
        results.append({
            "model": kind, "epochs": epochs, "best_epoch": selected["epoch"],
            "val_map50": selected["val_map50"], "val_map50_95": selected["val_map50_95"], **metrics,
        })
        _, precision, recall = precision_recall(predictions, targets)
        axis.plot(recall[:, 0], precision[:, 0], label=kind)
        save_example_grid(args.output / kind / "test_examples.png", test_data, predictions, metrics["threshold"], args.seed)
        print(f"{kind}: test AP50={metrics['map50']:.2%}, AP50–95={metrics['map50_95']:.2%}", flush=True)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall at IoU 0.50", ylabel="Precision")
    axis.legend()
    figure.savefig(args.output / "test_precision_recall.png", dpi=150)
    plt.close(figure)
    save_table(args.output / "comparison.csv", results)
    write_report(args.output, results, audit, anchors)


if __name__ == "__main__":
    main()
