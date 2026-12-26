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

    baseline, frozen, finetuned = segmentation
    improvement = f"{(finetuned['val_iou'] - baseline['val_iou']) * 100:+.2f}".replace(".", ",")
    classifier_loss = f"{classification['val_loss']:.4f}".replace(".", ",")
    report = [
        "# ДЗ 2. Классификация 128×128 и U-Net", "",
        "## Классификация Tiny ImageNet", "",
        f"Классификатор Tiny ImageNet получил **{percent(classification['val_accuracy'])}** на валидации "
        f"после эпохи {classification['epoch']}. Кросс-энтропия на этой эпохе — {classifier_loss}.",
        "",
        "## Сегментация MOON", "",
        "Все три модели проверены на одной выборке MOON. В таблицу попала лучшая по IoU эпоха каждого варианта.", "",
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
        f"С замороженным энкодером IoU составил {percent(frozen['val_iou'])}, "
        f"у базовой U-Net — {percent(baseline['val_iou'])}. После разморозки и дополнительного обучения "
        f"IoU вырос до **{percent(finetuned['val_iou'])}**. Разница с базовой U-Net составила {improvement} п.п. "
        "В последнем запуске использовались и предобученные веса, и дополнительные эпохи обучения.",
        "",
        "- [Графики сегментации](segmentation_comparison.png)",
        "- [Четыре маски базовой U-Net](baseline_unet/predicted_masks.png)",
        "- [Маски модели с замороженным энкодером](frozen_unet/predicted_masks.png)",
        "- [Маски после тонкой настройки](finetuned_unet/predicted_masks.png)",
        "",
        "Полные панели с рендером, предсказанием и эталонной маской сохраняются в локальные `examples.png` "
        "рядом с результатами каждого варианта.",
    ])
    if (output / "classifier" / "accuracy.png").is_file():
        report.insert(6, "[Точность](classifier/accuracy.png) и [потери](classifier/loss.png) по эпохам.")
        report.insert(7, "")
    (output / "report.md").write_text("\n".join(report) + "\n")
