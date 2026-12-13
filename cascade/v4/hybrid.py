"""Сравнение вариантов ансамбля на групповых разбиениях."""

import json
import sys
from copy import copy
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/v4"
sys.path.insert(0, str(ROOT / "cascade/v3"))
from next_round import REFERENCE, compare  # noqa: E402
from repeat import CATEGORIES, NONE, fit, load, metrics, prepare, write  # noqa: E402


def extend(old, split):
    new = copy(old)
    with np.load(OUT / split / "stack.npz") as f:
        if not np.array_equal(f["owner"], old.owner) or not np.array_equal(f["texts"], old.text):
            raise ValueError("Row mismatch")
        features = f["features"]
        scores = f["weighted"]
    new.x = np.column_stack([old.x, features[:, [0, 1, 2, 3, 10, 11, 13, 14]], scores])
    new.best = [(NONE, -100, 0.0) for _ in old.cs]
    for i, t, p, z in zip(old.owner, old.text, scores, features, strict=True):
        if p > new.best[i][1]:
            new.best[i] = (t, float(p), float(z[13]))
    return new


def decide(old, new, folds, fit_on):
    m, b = fit(fit_on[0], old, folds)
    base = compare(old, m, b)
    _, b2 = fit(fit_on[1], new, folds)
    augmented = compare(new, m, b2)["context"]
    result = {"submitted": base["base"], "context": base["context"], "augmented": augmented}
    names = ("rescue", "filter", "guard", "rerank", "support", "combined")
    for k in names:
        result[k] = base["context"].copy()
    for i, (y, (t, q), (u, _s), (candidate, logit, knn)) in enumerate(
        zip(base["context"], b, b2, new.best, strict=True)
    ):

        if y == NONE and t == candidate and q >= 0.20 and logit > 1:
            result["rescue"][i] = candidate
            result["combined"][i] = candidate
        if y != NONE and logit < -2.5 and q < 0.45:
            result["filter"][i] = NONE
            result["combined"][i] = NONE
        if y != NONE and t == u == candidate and q >= 0.65 and logit > 1:
            result["rerank"][i] = t
        if y == NONE and augmented[i] == candidate != NONE and knn > 0.5:
            result["support"][i] = candidate
        if y == NONE and t == candidate and q >= 0.25 and logit > 0.5 and knn > 0.5:
            result["guard"][i] = candidate
        if y != NONE and q < 0.5 and logit < -1.5 and knn < 0.1:
            result["guard"][i] = NONE
    result["goods"] = [
        augmented[i] if c.category == "Goods" else base["context"][i] for i, c in enumerate(old.cs)
    ]
    return result


def main():
    data, sig = load(ROOT / "artifacts/v3/input")
    p = ROOT / "artifacts/foundation"
    v = prepare("val", data[1], sig, p)
    w = extend(v, "dev")
    strata = [c.category + str(c.target != NONE) for c in v.cs]
    groups = [str(c.group) for c in v.cs]
    results = {}
    for seed in [0, *range(1001, 1021)]:
        folds = list(
            StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(strata, strata, groups)
            if seed
            else StratifiedKFold(5, shuffle=True, random_state=723).split(strata, strata)
        )
        preds = decide(v, w, folds, (v, w))
        for k, pr in preds.items():
            m = metrics(v.cs, pr)
            results.setdefault(k, []).append([m["macro"], *[m[c]["f1"] for c in CATEGORIES]])
            if seed == 0:
                write(OUT / f"val_{k}.csv", v.cs, pr)
    (OUT / "comparison.json").write_text(json.dumps(results, indent=2))
    for k, rows in results.items():
        a = np.array(rows)
        print(
            k,
            a[0].round(5),
            round(a[1:, 0].mean(), 6),
            sum(a[1:, 0] > np.array(results["context"])[1:, 0]),
            flush=True,
        )
    if "--val-only" in sys.argv:
        return
    test = prepare("test", data[2], sig, p)
    current = extend(test, "final")
    answers = decide(test, current, [(np.arange(len(v.cs)), np.arange(len(test.cs)))], (v, w))
    for k, pr in answers.items():
        write(OUT / f"test_{k}.csv", test.cs, pr)
        print(k, sum(x != y for x, y in zip(pr, answers["submitted"], strict=True)))
    if (OUT / "test_submitted.csv").read_bytes() != REFERENCE.read_bytes():
        raise ValueError("Run mismatch")


if __name__ == "__main__":
    main()
