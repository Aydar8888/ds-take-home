"""Расчёт метрик точного извлечения и разбор ошибок."""

from collections import Counter
from statistics import mean

CATEGORIES = ("Goods", "Realty", "Services", "Transport")


def error_kind(gold: str, prediction: str) -> str:
    """Разделить пропуски, лишние цены и неверные фрагменты."""
    if gold == prediction:
        return "точно" if gold != "NONE" else "нет цены"
    if prediction == "NONE":
        return "пропуск"
    if gold == "NONE":
        return "лишняя цена"
    return "другая строка"


def evaluate(
    rows: list[dict[str, str]], answers: list[str],
) -> dict[str, float]:
    """Усреднить F1 четырёх категорий с одинаковыми весами."""
    groups = {name: Counter() for name in CATEGORIES}
    for row, answer in zip(rows, answers, strict=True):
        groups[row["vertical"]][error_kind(row["target"], answer)] += 1
    result = {}
    for name, counts in groups.items():
        doubled = 2 * counts["точно"]
        errors = counts["пропуск"] + counts["лишняя цена"] + 2 * counts["другая строка"]
        result[name] = doubled / (doubled + errors) if doubled + errors else 0.0
    result["Macro-F1"] = mean(result.values())
    return result
