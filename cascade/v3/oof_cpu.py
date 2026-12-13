"""Обучение CatBoost и LinearSVC на пяти групповых разбиениях train."""

import re
from pathlib import Path
import numpy as np
from common import load, save
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "artifacts/v5"
DEST.mkdir(exist_ok=True)
data, sig = load(ROOT / "artifacts/v3/input")
rows, x, y, bounds = data[0]
owner = np.repeat(np.arange(len(rows)), np.diff(bounds))


def norm(t):
    return re.sub(r"\d+", "0", " ".join(t.lower().split()))


def docs(rows):
    for r in rows:
        ms = r["messages"]
        for m, l, h in r["spans"]:
            t = ms[m]["text"]
            prev = norm(ms[m - 1]["text"])[-60:] if m else ""
            after = norm(ms[m + 1]["text"])[:45] if m + 1 < len(ms) else ""
            left, right = norm(t[:l])[-60:], norm(t[h:])[:50]
            yield f"{r['category']} {prev} | {left} @ {norm(t[l:h])} # {right} | {after} {left[-15:]} @ # {right[:15]}"


groups = [str([(m["side"], norm(m["text"])) for m in r["messages"]]) for r in rows]
strata = [r["category"] + str(r["offer"]) for r in rows]
folds = list(
    StratifiedGroupKFold(5, shuffle=True, random_state=723).split(rows, strata, groups)
)
z = [np.zeros((len(d[1]), 2)) for d in data]
texts = [list(docs(d[0])) for d in data]
for k, (a, b) in enumerate(folds):
    tr, va = np.isin(owner, a), np.isin(owner, b)
    print("fold", k, flush=True)
    model = CatBoostClassifier(
        iterations=460,
        depth=7,
        learning_rate=0.085,
        l2_leaf_reg=5,
        random_seed=723 + k,
        thread_count=5,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x[tr], y[tr])
    z[0][va, 0] = model.predict(x[va], prediction_type="RawFormulaVal")
    for j in [1, 2]:
        z[j][:, 0] += model.predict(data[j][1], prediction_type="RawFormulaVal") / len(
            folds
        )
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=6,
        max_features=90000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    mat = vec.fit_transform(texts[0][i] for i in np.flatnonzero(tr))
    clf = LinearSVC(C=1.5, dual=True, random_state=723).fit(mat, y[tr])
    z[0][va, 1] = clf.decision_function(
        vec.transform(texts[0][i] for i in np.flatnonzero(va))
    )
    for j in [1, 2]:
        z[j][:, 1] += clf.decision_function(vec.transform(texts[j])) / len(folds)
    del mat
save(DEST / "oof.npz", sig, z[1], z[2], train=z[0])
