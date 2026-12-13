"""Признаки CatBoost и LinearSVC для стекинга с RuModernBERT."""

import json

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .paths import OUT, V3, WORK


def build() -> None:
    """Объединить отложенные прогнозы и вычислить оценки для test без его разметки."""
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    lengths = []
    for split in ("train", "val", "test"):
        data = json.loads((V3 / "input" / f"{split}.json").read_text())
        rows.extend(data)
        lengths.append(len(data))
    count = lengths[0]
    groups = {}
    keys = []
    for row in rows[:count]:
        key = tuple((m["side"], " ".join(m["text"].lower().split())) for m in row["messages"])
        keys.append(groups.setdefault(key, len(groups)))
    strata = [row["category"] + str(row["offer"]) for row in rows[:count]]
    folds = np.full(count, -1)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=2026)
    for fold, (_, held) in enumerate(splitter.split(keys, strata, keys)):
        folds[held] = fold
    owners = np.repeat(np.arange(len(rows)), [len(row["spans"]) for row in rows])
    train_end, val_end = np.searchsorted(owners, [count, count + lengths[1]])
    training = np.full((train_end, 2), np.nan)
    validation, testing = [], []
    for fold in range(5):
        with np.load(OUT / f"v4/dev/fold{fold}.npz") as saved:
            hold = saved["hold"]
            if not np.array_equal(hold, np.flatnonzero(folds[owners[:train_end]] == fold)):
                raise ValueError("Разбиение V4 отличается от разбиения V8")
            training[hold] = saved["scores"][:len(hold)]
            validation.append(saved["scores"][len(hold):])
        with np.load(OUT / f"v4/final/fold{fold}.npz") as saved:
            testing.append(saved["scores"][len(saved["hold"]):])
    if not np.isfinite(training).all() or len(testing[0]) != len(owners) - val_end:
        raise ValueError("Неполные прогнозы по фолдам")
    np.savez_compressed(
        WORK / "aux.npz", folds=folds, signature=(V3 / "input/signature.txt").read_text().strip(),
        train=training.astype("float16"), val=np.mean(validation, axis=0).astype("float16"),
        test=np.mean(testing, axis=0).astype("float16"),
    )


if __name__ == "__main__":
    build()
