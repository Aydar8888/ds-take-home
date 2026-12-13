"""Сравнение этапов каскада на размеченной выборке."""

import argparse
from pathlib import Path

from price.evaluation import CATEGORIES, evaluate
from price.pipeline import run
from price.schema import read_data


def compare(directory: Path) -> dict[str, dict[str, float]]:
    """Вычислить метрики всех этапов на одних диалогах."""
    rows = read_data(directory, "val")
    predictions = run(directory, "val")
    return {
        stage: evaluate(rows, [row[stage] for row in predictions])
        for stage in predictions[0] if stage != "chat_id"
    }


def main() -> None:
    """Вывести сводную таблицу без содержимого диалогов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    print("Этап", *CATEGORIES, "Macro-F1", sep="\t")
    for stage, scores in compare(args.data).items():
        print(stage, *(f"{value:.6f}" for value in scores.values()), sep="\t")


if __name__ == "__main__":
    main()
