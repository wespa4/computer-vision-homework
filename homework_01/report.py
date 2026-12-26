import argparse
import csv
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{float(value):.2%}".replace(".", ",")


def integer(value):
    return f"{int(value):,}".replace(",", " ")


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
        "| Эксперимент | Каналы | Блоки | Активация | Параметры | Лучшая эпоха | Val accuracy | Train accuracy | Val accuracy в конце |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in runs:
        table.append(
            f"| {row['experiment']} | {row['channels']} | {row['blocks']} | {row['activation']} | "
            f"{integer(row['parameters'])} | {row['best_epoch']} | {percent(row['best_val_accuracy'])} | "
            f"{percent(row['train_accuracy_at_best_epoch'])} | {percent(row['last_val_accuracy'])} |"
        )

    score = f"{float(test['macro_f1']):.4f}".replace(".", ",")
    gap = f"{full_gap * 100:.2f}".replace(".", ",")
    report = [
        "# ДЗ 1. ResNet18 на Tiny ImageNet",
        "",
        f"Для каждого варианта было отведено {number_of_epochs} эпох, для финального запуска — {final_epochs}. "
        f"У базовой модели {integer(baseline['parameters'])} параметров при лимите 5 млн. "
        "Точность на обучении и валидации приведена для эпохи с лучшей валидацией. "
        "Последний столбец показывает точность в конце прогона.",
        "",
        *table,
        "",
        "## Что показали эксперименты",
        "",
        f"При выборе числа каналов лучший результат дала схема `{channels['channels']}` "
        f"с точностью {percent(channels['best_val_accuracy'])}. Глубина сравнивалась на сетях "
        f"с четырьмя стадиями и каналами `{depth['channels']}`. Лучше всего сработало распределение "
        f"блоков `{depth['blocks']}`. Пик валидации пришёлся на {depth['best_epoch']}-ю эпоху "
        f"({percent(depth['best_val_accuracy'])}). В сравнении активаций лучше всего сработала "
        f"`{activation['activation']}` с точностью {percent(activation['best_val_accuracy'])}.",
        "",
        f"На последней эпохе базовая модель показала {percent(baseline_last['train_accuracy'])} на обучении "
        f"и {percent(baseline_last['val_accuracy'])} на валидации. Разрыв в {gap} п.п. говорит о переобучении. "
        f"В опытах с глубиной разрывы к концу обучения составили {', '.join(depth_gaps)} п.п.",
        "",
        "## Тестовая выборка",
        "",
        f"Для теста взяты веса финальной модели с эпохи {test['checkpoint_epoch']}. "
        f"На валидации эта модель набрала {percent(final['best_val_accuracy'])}. "
        f"На {test['examples']} отложенных изображениях точность составила **{percent(test['accuracy'])}**, "
        f"macro F1 — **{score}**. Модель верно распознала {percent(strongest['recall'])} изображений класса "
        f"`{strongest['class']}` и {percent(weakest['recall'])} изображений класса `{weakest['class']}`.",
        "",
        "- Базовая модель — [архитектура](baseline/architecture.txt), [accuracy](baseline/accuracy.png) и [loss](baseline/loss.png)",
        "- Изменение каналов — [accuracy](channels_accuracy.png) и [loss](channels_loss.png)",
        "- Изменение глубины — [accuracy](depth_accuracy.png)",
        "- Изменение активации — [accuracy](activation_accuracy.png)",
        "- Тест — [метрики по классам](final/test_per_class.csv), [матрица ошибок](final/confusion_matrix.png) "
        "и [классы десяти примеров](final/example_predictions.csv)",
        "",
        "Полная панель с изображениями сохраняется локально в `final/test_examples.png`.",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the homework report from completed experiments")
    parser.add_argument("output", type=Path)
    write_report(parser.parse_args().output)
