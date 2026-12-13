"""Поиск соседей по тексту без готовых индексов."""

import json
import re
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .paths import V3, WORK


def documents(row: dict) -> tuple[str, str, str, str]:
    """Построить четыре представления переписки без привязки к сумме."""
    buyer, conversation, numbers = [], [], []
    for message in row["messages"]:
        text = re.sub(r"<[^>]*>", " ", message["text"].lower())
        masked = re.sub(r"\d+", "0", text)
        conversation.append(("п " if not message["side"] else "с ") + masked)
        if not message["side"]:
            buyer.append(masked)
            if "0" in masked:
                numbers.append(masked)
    plain = " ".join(buyer)
    return plain, " ".join(conversation), " ".join(numbers), plain


def build() -> None:
    """Искать пять соседей каждого вида только внутри своей категории."""
    WORK.mkdir(parents=True, exist_ok=True)
    result = {}
    groups = defaultdict(list)
    for split in ("train", "val", "test"):
        for row in json.loads((V3 / "input" / f"{split}.json").read_text()):
            groups[row["category"]].append((row["id"], split, documents(row)))
    for name, rows in groups.items():
        print("Соседи", name, flush=True)
        train = [item for item in rows if item[1] == "train"]
        query = [item for item in rows if item[1] != "train"]
        for view in range(4):
            vectorizer = TfidfVectorizer(
                analyzer="word" if view == 3 else "char",
                ngram_range=(1, 2) if view == 3 else (3, 5),
                min_df=2, max_features=60000, sublinear_tf=True, dtype=np.float32,
            )
            matrix = vectorizer.fit_transform(item[2][view] for item in train)
            external = vectorizer.transform(item[2][view] for item in query)
            for start in range(0, len(query), 64):
                values = (external[start:start + 64] @ matrix.T).toarray()
                for offset, scores in enumerate(values):
                    key = query[start + offset][0]
                    nearest = np.argsort(-scores, kind="stable")[:5]
                    record = result.setdefault(key, {"ids": [], "similarity": 0.0})
                    record["ids"].append([train[i][0] for i in nearest])
                    record["similarity"] += float(scores[nearest[0]]) / 4
    (WORK / "neighbors.json").write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    build()
