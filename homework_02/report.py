import csv

from training import plt


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{float(value):.2%}".replace(".", ",")


def write_report(output, classification, segmentation):
    names = {
        "baseline_unet": "Базовая U-Net",
        "frozen_unet": "Замороженный энкодер",
        "finetuned_unet": "Тонкая настройка",
    }
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for row in segmentation:
        variant = row["variant"]
        history = read_table(output / variant / "metrics.csv")
        for axis, key, label in zip(
            axes, ("val_iou", "val_dice", "val_pixel_accuracy"), ("IoU", "Dice", "Pixel accuracy")
        ):
            axis.plot(
                [int(entry["epoch"]) for entry in history],
                [float(entry[key]) for entry in history],
                marker="o", label=variant,
            )
            axis.set(xlabel="Epoch within training phase", ylabel=label)
    axes[-1].legend()
    figure.savefig(output / "segmentation_comparison.png", dpi=150)
    plt.close(figure)

    best = max(segmentation, key=lambda row: row["val_iou"])
    classifier_loss = f"{classification['val_loss']:.4f}".replace(".", ",")
    report = [
        "# ДЗ 2. Классификация 128×128 и U-Net", "",
        "## Классификация Tiny ImageNet", "",
        f"На лучшей эпохе {classification['epoch']} точность на валидации составила "
        f"**{percent(classification['val_accuracy'])}**, cross-entropy — {classifier_loss}.",
        "",
        "## Сегментация MOON", "",
        "Все результаты в таблице получены на одном валидационном разбиении. "
        "Для каждой модели выбрана эпоха с максимальным IoU.", "",
        "| Модель | Эпоха | Обучаемых параметров | IoU | Dice | Pixel accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in segmentation:
        report.append(
            f"| {names[row['variant']]} | {row['epoch']} | {row['trainable']:,} | "
            f"{percent(row['val_iou'])} | {percent(row['val_dice'])} | {percent(row['val_pixel_accuracy'])} |"
        )
    report.extend([
        "",
        f"Лучший IoU на валидации показал вариант «{names[best['variant']]}» "
        f"с результатом **{percent(best['val_iou'])}**.",
        "",
        "- [Графики сегментации](segmentation_comparison.png)",
        "- [Предсказания базовой модели](baseline_unet/examples.png)",
        "- [Предсказания с замороженным энкодером](frozen_unet/examples.png)",
        "- [Предсказания после тонкой настройки](finetuned_unet/examples.png)",
    ])
    if (output / "classifier" / "accuracy.png").is_file():
        report.insert(6, "[График точности](classifier/accuracy.png) и [график loss](classifier/loss.png).")
        report.insert(7, "")
    (output / "report.md").write_text("\n".join(report) + "\n")
