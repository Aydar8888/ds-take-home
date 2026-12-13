"""Сборка прогноза по диалогу и выходам моделей."""

import csv
import json
import re
from pathlib import Path

from . import budget, context, final, intent, origin, ranking, reply, rerank, units
from .schema import Dialogue, Messages, Scores, fragment, load_scores, read_data


def by_neighbors(
    buyer: list[str], price: str, candidate: str, votes: int, scores: Scores,
    train: list[bool],
) -> str:
    """Использовать соседей из train при расхождении моделей."""
    labels = [train[i] for group in scores["neighbors"] for i in group]
    rate = sum(labels) / len(labels)
    similarity = scores["similarity"]
    query = candidate if price == "NONE" else price
    text = " ".join(x.lower() for x in buyer if query in x)
    if votes >= 4 and similarity >= 0.3 and rate <= 0.35 and scores["probability"] < 0.5:
        if not re.search(
            "могу предложить|готов купить|бюджет|в пределах|у меня есть|возьму|"
            "собрать|даю|дою|уложиться|заберу", text,
        ):
            return "NONE"
    if price == "NONE" and votes <= 1 and rate >= 0.7 and similarity >= 0.5:
        if not re.search("скин|доплат|скидк|уступ|достав", text):
            return candidate
    return price


def initial(
    messages: Messages, category: str, scores: Scores,
) -> dict[str, str]:
    """Сохранить решения отдельных этапов для сравнения на валидации."""
    row = Dialogue(messages=messages, category=category, spans=scores["spans"])
    routed, veto = [fragment(messages, p) for p in scores["models"][:2]]
    trace = {"Ансамбль": routed}
    price = routed if category == "Services" else veto
    if price == "NONE":
        price = intent.recover(row, veto)
    elif intent.reject(messages, price):
        price = "NONE"
    trace["Намерение"] = price
    price, reason = context.reconsider(row, price)
    if not reason:
        price, _ = context.refine(row, price, veto)
    trace["Контекст"] = price
    return trace


def predict(
    messages: Messages, category: str, scores: Scores, train: list[bool],
) -> dict[str, str]:
    """Пройти от выбора ветки до финальных проверок."""
    trace = initial(messages, category, scores)
    price = trace["Контекст"]
    buyer = [m["text"] for m in messages if not m["side"]]
    seven, eight = [fragment(messages, p) for p in scores["models"][2:]]
    candidate = fragment(messages, scores["candidate"])
    folds = [fragment(messages, span) for span in scores["folds"]]
    votes = folds.count("NONE")
    price = rerank.decide(price, candidate, scores["probability"], seven, eight, messages)
    trace["Ранжирование"] = price
    price = by_neighbors(buyer, price, candidate, votes, scores, train)
    trace["Соседи"] = price
    price = reply.recover(messages, category, price, candidate, votes, scores["probability"])
    trace["Ответ о цене"] = price
    if price == "NONE" and category == "Services":
        price = origin.offer(messages)
    elif price != "NONE" and origin.reject(messages, price):
        price = "NONE"
    trace["Автор суммы"] = price
    options = set(folds)
    options.update(fragment(messages, span) for span in scores["spans"])
    price = ranking.select(messages, price, options)
    trace["Повторный торг"] = price
    if price == "NONE":
        price, _ = budget.extract(messages, category)
    trace["Бюджет"] = price
    price, _ = units.refine(buyer, price)
    trace["Единицы"] = price
    if category == "Transport" and price != "NONE":
        price = final.review_transport(messages, price)
    trace["Обмен"] = price
    price = final.finish(messages, category, price)
    if price != "NONE" and not any(price in text for text in buyer):
        raise ValueError("Ответ отсутствует в сообщениях покупателя")
    trace["Условия сделки"] = price
    return trace


def run(directory: Path, split: str) -> list[dict[str, str]]:
    """Применить каскад в порядке исходного CSV."""
    train = [row["target"] != "NONE" for row in read_data(directory, "train")]
    rows = read_data(directory, split)
    result = []
    for row, scores in zip(rows, load_scores(split), strict=True):
        trace = predict(json.loads(row["payload"]), row["vertical"], scores, train)
        result.append({"chat_id": row["chat_id"], **trace})
    return result


def save(rows: list[dict[str, str]], path: Path, stage: str = "Условия сделки") -> None:
    """Записать ровно один прогноз на диалог."""
    if len({row["chat_id"] for row in rows}) != len(rows):
        raise ValueError("Повтор идентификатора")
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((row["chat_id"], row[stage]) for row in rows)
