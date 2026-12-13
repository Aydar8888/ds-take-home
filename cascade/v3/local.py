"""Модели наличия цены и точного совпадения кандидата."""

import re
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from common import load, save
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parents[2] / "artifacts/v3"


def doc(rows):
    for r in rows:
        yield (
            r["category"]
            + " "
            + " ".join(
                ("S " if m["side"] else "B ") + re.sub(r"\d+", "0", m["text"])
                for m in r["messages"]
            )
        )


def aggregate(ds, lex):
    rows, x, _, bounds = ds
    z = np.zeros((len(rows), 3 * x.shape[1] + 3), np.float32)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if a < b:
            z[i, :-3] = np.r_[x[a:b].min(0), x[a:b].max(0), x[a:b].mean(0)]
        z[i, -3:] = [lex[i], b - a, len(rows[i]["messages"])]
    return z


def model(depth, iterations):
    return CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=0.065,
        random_seed=723,
        l2_leaf_reg=6,
        thread_count=5,
        verbose=150,
        allow_writing_files=False,
    )


def main():
    data, sig = load(OUT / "input")
    rows, x, y, bounds = data[0]
    truth = np.array([r["offer"] for r in rows], int)
    groups = [
        str([(m["side"], " ".join(m["text"].lower().split())) for m in r["messages"]]) for r in rows
    ]
    strata = [r["category"] + str(r["offer"]) for r in rows]
    texts = list(doc(rows))
    ext = [list(doc(ds[0])) for ds in data[1:]]
    lex = [np.zeros(len(ds[0])) for ds in data]
    print("Training presence classifier", flush=True)
    for fold, (a, b) in enumerate(
        StratifiedGroupKFold(4, shuffle=True, random_state=723).split(truth, strata, groups)
    ):
        print("Lexical fold", fold + 1, flush=True)
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=5,
            max_features=55000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        mat = vec.fit_transform(texts[i] for i in a)
        clf = LogisticRegression(C=5, solver="liblinear", random_state=723).fit(mat, truth[a])
        lex[0][b] = clf.decision_function(vec.transform(texts[i] for i in b))
        for dest, docs in zip(lex[1:], ext, strict=True):
            dest += clf.decision_function(vec.transform(docs)) / 4
    feats = [aggregate(ds, values) for ds, values in zip(data, lex, strict=True)]
    presence = model(6, 500).fit(feats[0], truth)
    presence.save_model(str(OUT / "presence.cbm"))
    save(OUT / "presence.npz", sig, *[presence.predict_proba(f)[:, 1] for f in feats[1:]])
    print("Training expanded span classifier", flush=True)
    rank = model(7, 600).fit(x, y)
    rank.save_model(str(OUT / "expanded.cbm"))
    save(
        OUT / "expanded.npz",
        sig,
        *[rank.predict(ds[1], prediction_type="RawFormulaVal") for ds in data[1:]],
    )


if __name__ == "__main__":
    main()
