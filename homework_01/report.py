import argparse
import csv
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{float(value):.2%}".replace(".", ",")


def best(rows):
    return max(rows, key=lambda row: float(row["best_val_accuracy"]))


def write_report(output):
    runs = read_rows(output / "comparison.csv")
    test, = read_rows(output / "final" / "test_summary.csv")
    class_metrics = read_rows(output / "final" / "test_per_class.csv")
    strongest = max(class_metrics, key=lambda row: float(row["recall"]))
    weakest = min(class_metrics, key=lambda row: float(row["recall"]))
    baseline = runs[0]
    final = runs[-1]
    winner = best(runs)
    channels = best([row for row in runs if row["experiment"].startswith("channels_")])
    depth = best([row for row in runs if row["experiment"].startswith("depth_")])
    activation = best([row for row in runs if row["experiment"].startswith("activation_")])
    number_of_epochs = len(read_rows(output / baseline["run_directory"] / "metrics.csv"))
    final_epochs = len(read_rows(output / final["run_directory"] / "metrics.csv"))
    baseline_last = read_rows(output / "baseline" / "metrics.csv")[-1]
    full_gap = float(baseline_last["train_accuracy"]) - float(baseline_last["val_accuracy"])
    depth_gaps = []
    for row in runs:
        if row["experiment"].startswith("depth_"):
            last = read_rows(output / row["run_directory"] / "metrics.csv")[-1]
            gap = float(last["train_accuracy"]) - float(last["val_accuracy"])
            blocks = row["blocks"].replace("-", "–")
            formatted_gap = f"{gap * 100:.2f}".replace(".", ",")
            depth_gaps.append(f"`{blocks}` — {formatted_gap}")

    table = [
        "| Эксперимент | Каналы | Блоки | Активация | Параметры | Лучшая эпоха | Val accuracy | Train accuracy |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in runs:
        table.append(
            f"| {row['experiment']} | {row['channels']} | {row['blocks']} | {row['activation']} | "
            f"{int(row['parameters']):,} | {row['best_epoch']} | {percent(row['best_val_accuracy'])} | "
            f"{percent(row['train_accuracy_at_best_epoch'])} |"
        )

    score = f"{float(test['macro_f1']):.4f}".replace(".", ",")
    gap = f"{full_gap * 100:.2f}".replace(".", ",")
    report = [
        "# ДЗ 1. ResNet18 на Tiny ImageNet",
        "",
        f"Архитектурные варианты обучались по {number_of_epochs} эпох, финальная модель — {final_epochs}. "
        "Точность в таблице измерена на эпохе с максимальной validation accuracy.",
        "",
        *table,
        "",
        f"Среди вариантов ширины лучше сработал `{channels['channels']}` "
        f"({percent(channels['best_val_accuracy'])}). При изменении глубины лучшими стали блоки "
        f"`{depth['blocks']}` ({percent(depth['best_val_accuracy'])} на эпохе {depth['best_epoch']}). "
        f"Среди активаций лучший результат дала `{activation['activation']}` "
        f"({percent(activation['best_val_accuracy'])}). "
        f"Максимальная точность на валидации во всей серии — {percent(winner['best_val_accuracy'])} "
        f"в эксперименте `{winner['experiment']}`.",
        "",
        f"К {number_of_epochs}-й эпохе базовой модели разрыв между train и validation accuracy "
        f"достиг {gap} процентного пункта, что указывает на переобучение. "
        f"Разрывы после последней эпохи экспериментов с глубиной в процентных пунктах — "
        f"{', '.join(depth_gaps)}.",
        "",
        f"На {test['examples']} отложенных изображениях финальная модель показала "
        f"**{percent(test['accuracy'])} accuracy** и **{score} macro F1**. "
        f"Чекпоинт выбран по валидации на эпохе {test['checkpoint_epoch']}, а тестовая выборка "
        "использована только для итоговой оценки.",
        f"Лучший recall у класса `{strongest['class']}` ({percent(strongest['recall'])}), "
        f"самый низкий — у `{weakest['class']}` ({percent(weakest['recall'])}).",
        "",
        "- Базовая модель — [accuracy](baseline/accuracy.png) и [loss](baseline/loss.png)",
        "- Изменение каналов — [accuracy](channels_accuracy.png) и [loss](channels_loss.png)",
        "- Изменение глубины — [accuracy](depth_accuracy.png)",
        "- Изменение активации — [accuracy](activation_accuracy.png)",
        "- Тест — [метрики по классам](final/test_per_class.csv), [матрица ошибок](final/confusion_matrix.png) "
        "и [примеры предсказаний](final/test_examples.png)",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the homework report from completed experiments")
    parser.add_argument("output", type=Path)
    write_report(parser.parse_args().output)
