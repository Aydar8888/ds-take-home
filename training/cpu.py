"""Обучаемая на CPU версия каскада для проверки на чистом наборе данных."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .paths import DATA, OUT, ROOT, V3, V8, WORK
from .assemble import assemble, read
from price.pipeline import save
from price.schema import fragment


def candidate_texts(rows: list[dict]) -> list[str]:
    """Соединить локальное окно кандидата с предыдущей репликой."""
    docs = []
    for row in rows:
        messages = row["messages"]
        for index, start, end in row["spans"]:
            text = messages[index]["text"]
            previous = messages[index - 1]["text"][-50:] if index else ""
            left = text[max(0, start - 60):start]
            right = text[end:end + 60]
            docs.append(f"{row['category']} {previous} {left} [{text[start:end]}] {right}")
    return docs


def write_branch(rows: list[dict], values: np.ndarray, path: Path) -> None:
    """Выбрать максимальный положительный логит в каждом диалоге."""
    records = []
    offset = 0
    for row in rows:
        spans = row["spans"]
        scores = values[offset:offset + len(spans)]
        offset += len(spans)
        span = spans[int(scores.argmax())] if len(scores) and scores.max() > 0 else None
        records.append({"chat_id": row["id"], "price": fragment(row["messages"], span)})
    path.parent.mkdir(parents=True, exist_ok=True)
    save(records, path, "price")


def fit() -> None:
    """Построить OOF-оценки без обращения к готовым прогнозам."""
    from training.v8.stack import run

    WORK.mkdir(exist_ok=True, parents=True)
    shutil.copytree(V3 / "input", WORK / "input", dirs_exist_ok=True)
    shutil.copy2(DATA / "val.csv", WORK / "val.csv")
    parts = ["train", "val", "test"]
    inputs = WORK / "input"
    rows = [json.loads((inputs / f"{s}.json").read_text()) for s in parts]
    docs = [candidate_texts(group) for group in rows]
    numeric = []
    for split in parts:
        with np.load(inputs / f"{split}.npz") as features:
            numeric.append(features["x"])
            if split == "train":
                labels = features["y"]
    signature = (inputs / "signature.txt").read_text().strip()
    strata = [r["category"] + str(r["offer"]) for r in rows[0]]
    groups = [" ".join(m["text"].lower() for m in r["messages"]) for r in rows[0]]
    owners = np.repeat(np.arange(len(groups)), [len(r["spans"]) for r in rows[0]])
    folds = np.full(len(groups), -1)
    aux = [np.zeros((len(x), 2), dtype=np.float32) for x in numeric]
    splitters = StratifiedGroupKFold(5, shuffle=True, random_state=723)
    V8.mkdir(exist_ok=True, parents=True)
    for fold, (_, hold) in enumerate(splitters.split(groups, strata, groups)):
        print("Фолд", fold + 1, flush=True)
        folds[hold] = fold
        idx = np.flatnonzero(np.isin(owners, hold))
        train = np.flatnonzero(~np.isin(owners, hold))
        tree = HistGradientBoostingClassifier(
            max_iter=110, max_leaf_nodes=20, l2_regularization=2, early_stopping=False,
            random_state=723 + fold,
        ).fit(numeric[0][train], labels[train])
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=4,
                                     max_features=40000, sublinear_tf=True, dtype=np.float32)
        matrix = vectorizer.fit_transform(docs[0][j] for j in train)
        svm = LinearSVC(C=0.65, dual=True, random_state=723).fit(matrix, labels[train])
        combined = []
        for k in range(3):
            x = numeric[k] if k else numeric[0][idx]
            text = docs[k] if k else [docs[0][j] for j in idx]
            scores = np.column_stack((tree.decision_function(x),
                                      svm.decision_function(vectorizer.transform(text))))
            if k:
                aux[k] += scores / 5
            else:
                aux[0][idx] = scores
            combined.append(0.55 * scores[:, 0] + 1.8 * scores[:, 1])
        np.savez(V8 / f"fold_{fold}.npz", idx=idx, oof=combined[0], val=combined[1],
                 test=combined[2], signature=signature, complete=True, smoke=False)
    np.savez(WORK / "aux.npz", folds=folds, signature=signature, train=aux[0], val=aux[1], test=aux[2])
    single = {}
    for k in (1, 2):
        split, scores = parts[k], aux[k]
        single[split] = scores[:, 0]
        write_branch(rows[k], scores[:, 0], V3 / f"repeat/{split}_routed.csv")
        write_branch(rows[k], 0.55 * scores[:, 0] + 1.8 * scores[:, 1],
                     OUT / f"referee/veto/{split}.csv")
    np.savez(V8 / "fold_-1.npz", **single)
    assemble(first=True)
    os.chdir(WORK)
    run(False)
    assemble()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        fit()
