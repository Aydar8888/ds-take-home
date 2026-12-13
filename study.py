"""Сводки по диалогам, графики и ошибки на валидации."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

from price.evaluation import CATEGORIES, error_kind, evaluate
from price.pipeline import run
from price.schema import ROOT, read_data

BLUE = "#2259a6"
TEAL = "#008477"
INK = "#162e47"
FIGURES = ROOT / "figures"


def describe(directory: Path, split: str) -> pd.DataFrame:
    """Собрать признаки диалогов без сохранения текстов и идентификаторов."""
    rows = read_data(directory, split)
    seen = set()
    records = []
    for row in rows:
        messages = json.loads(row["payload"])
        buyer = [m["text"] for m in messages if not m["side"]]
        clean = re.sub(r"<[^>]+>", "", " ".join(buyer))
        record = {
            "Категория": row["vertical"],
            "Сообщений": len(messages),
            "Повтор ID": int(row["chat_id"] in seen),
            "Нет покупателя": int(not buyer),
            "Несколько чисел": int(len(re.findall(r"\d+", clean)) > 1),
        }
        seen.add(row["chat_id"])
        if split != "test":
            target = row["target"]
            record["Цена"] = int(target != "NONE")
            record["Вне реплик"] = int(target != "NONE" and not any(target in t for t in buyer))
        records.append(record)
    return pd.DataFrame(records)


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Сравнить объём, длину диалогов и долю цен по категориям."""
    groups = frame.groupby("Категория")
    table = groups.agg(
        Строк=("Сообщений", "size"),
        Медиана=("Сообщений", "median"),
        Повторы=("Повтор ID", "sum"),
        Без_покупателя=("Нет покупателя", "sum"),
    )
    table["P95"] = groups["Сообщений"].quantile(0.95)
    if "Цена" in frame:
        table["Цен"] = groups["Цена"].sum()
        table["Доля, %"] = groups["Цена"].mean() * 100
        table["Вне реплик"] = groups["Вне реплик"].sum()
    return table.round(2)


def diagnostics(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Получить траекторию качества и типы ошибок финального решения."""
    rows = read_data(directory, "val")
    predictions = run(directory, "val")
    scores = {
        stage: evaluate(rows, [p[stage] for p in predictions])
        for stage in predictions[0] if stage != "chat_id"
    }
    errors = [
        (r["vertical"], error_kind(r["target"], p["Условия сделки"]))
        for r, p in zip(rows, predictions, strict=True)
    ]
    counts = pd.DataFrame(errors, columns=["Категория", "Ответ"])
    return pd.DataFrame(scores).T, pd.crosstab(counts["Категория"], counts["Ответ"])


def decorate(ax: Axes, title: str) -> None:
    """Оформить оси и заголовок графика."""
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=15, pad=20)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=8)
    ax.grid(axis="y", color="#e3eaf2")
    ax.set_axisbelow(True)


def draw(directory: Path) -> None:
    """Построить графики по исходным CSV и текущему коду каскада."""
    FIGURES.mkdir(exist_ok=True)
    splits = {s: summary(describe(directory, s)) for s in ("train", "val", "test")}
    scores, errors = diagnostics(directory)
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    decorate(ax, "Доля диалогов с ценой покупателя, %")
    for offset, split, color in [(-0.18, "train", BLUE), (0.18, "val", TEAL)]:
        bars = ax.bar([i + offset for i in range(4)], splits[split]["Доля, %"],
                      0.34, label=split, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=4, color=INK)
    ax.set_xticks(range(4), CATEGORIES)
    ax.set_ylim(0, 62)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.savefig(FIGURES / "prevalence.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    decorate(ax, "Macro-F1 на валидации по этапам решения")
    values = scores["Macro-F1"]
    ax.plot(values.index, values, color=TEAL, marker="o", linewidth=2.4)
    ax.tick_params(axis="x", labelrotation=42, labelsize=9)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    for index, value in enumerate(values):
        ax.text(index, value + 0.003, f"{value:.4f}", ha="center", color=INK, fontsize=9)
    ax.set_ylim(0.89, 0.955)
    fig.savefig(FIGURES / "progress.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    decorate(ax, "Ошибки итогового решения на валидации, диалоги")
    kinds = ["лишняя цена", "пропуск", "другая строка"]
    errors[kinds].plot.bar(ax=ax, stacked=True, color=[BLUE, TEAL, "#df9245"], rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, label_type="center", color="white", weight="bold")
    ax.set_xlabel("")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIGURES / "errors.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    draw(parser.parse_args().data)
