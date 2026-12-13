"""Связь между обученными моделями и общими правилами."""

import csv
import json
from pathlib import Path

import numpy as np

from price.evaluation import evaluate
from price.pipeline import initial, predict, save
from price.schema import Messages, Scores, Span, fragment
from .paths import DATA, OUT, V3, V8, WORK


def read(path: Path) -> list[dict[str, str]]:
    """Прочитать CSV без приведения идентификаторов к числам."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def predictions(path: Path) -> dict[str, str]:
    """Восстановить соответствие идентификатора и выбранной строки."""
    return {r["chat_id"]: r["target_price"] for r in read(path)}


def locate(messages: Messages, value: str) -> Span | None:
    """Найти границы предсказания в исходной реплике покупателя."""
    if value == "NONE":
        return None
    for index, message in enumerate(messages):
        if not message["side"] and value in message["text"]:
            start = message["text"].index(value)
            return [index, start, start + len(value)]
    raise ValueError("Строка модели не найдена у покупателя")


def single_model(row: dict, logits: np.ndarray, current: str) -> str:
    """Разрешить одиночной модели заменить только одну цену на другую."""
    if current == "NONE" or not len(logits) or logits.max() <= 0:
        return current
    return fragment(row["messages"], row["spans"][int(logits.argmax())])


def assemble(first: bool = False) -> None:
    """Подготовить контекст перед обучением ранжировщика или собрать окончательные ответы."""
    WORK.mkdir(exist_ok=True, parents=True)
    training = read(DATA / "train.csv")
    truth = [r["target"] != "NONE" for r in training]
    index = {r["chat_id"]: i for i, r in enumerate(training)}
    if not first:
        neighbors = json.loads((WORK / "neighbors.json").read_text())
    for split in ("val", "test"):
        rows = json.loads((V3 / f"input/{split}.json").read_text())
        routed = predictions(V3 / f"repeat/{split}_routed.csv")
        veto = predictions(OUT / f"referee/veto/{split}.csv")
        if not first:
            audit = {r["chat_id"]: r for r in read(V8 / f"{split}_audit.csv")}
            strict = predictions(V8 / f"{split}_rerank.csv")
            if OUT.name == "cpu":
                with np.load(V8 / "fold_-1.npz") as z:
                    logits = z[split]
            else:
                single = predictions(WORK / f"rerank_{split}.csv")
        answers = []
        offset = 0
        for row in rows:
            key, messages, category = row["id"], row["messages"], row["category"]
            scores = Scores(
                spans=row["spans"],
                models=[locate(messages, p) for p in (routed[key], veto[key])],
                candidate=None,
                probability=0.0,
                folds=[],
                neighbors=[],
                similarity=0.0,
            )
            if first:
                trace = initial(messages, category, scores)
            else:
                info = audit[key]
                end = offset + len(row["spans"])
                if OUT.name == "cpu":
                    seven = single_model(row, logits[offset:end], info["Контекст"])
                else:
                    seven = single[key]
                offset = end
                scores["models"].extend(
                    locate(messages, p) for p in (seven, strict[key])
                )
                scores["candidate"] = locate(messages, info["candidate"])
                scores["probability"] = float(info["probability"])
                scores["folds"] = [
                    locate(messages, info[f"fold{i}"]) for i in range(1, 6)
                ]
                scores["neighbors"] = [
                    [index[k] for k in group] for group in neighbors[key]["ids"]
                ]
                scores["similarity"] = neighbors[key]["similarity"]
                trace = predict(messages, category, scores, truth)
                if trace["Контекст"] != info["Контекст"]:
                    raise ValueError(
                        "При ранжировании использованы другие исходные ответы"
                    )
            answers.append({"chat_id": key, **trace})
        name = "base.csv" if split == "val" else "answer.csv"
        if first:
            save(answers, WORK / name, "Контекст")
            continue
        if OUT.name == "cpu" and offset != len(logits):
            raise ValueError("Число оценок отличается от числа кандидатов")
        raw = read(DATA / f"{split}.csv")
        if [r["chat_id"] for r in raw] != [r["chat_id"] for r in answers]:
            raise ValueError("Изменился порядок строк")
        if split == "val":
            metrics = evaluate(raw, [a["Условия сделки"] for a in answers])
            print(metrics)
            (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
            save(answers, OUT / "validation.csv")
        else:
            save(answers, OUT / "answer.csv")
