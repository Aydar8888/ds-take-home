import pandas as pd
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker

from experiments.augment import load, rewrite
from experiments.candidates import money_features
from src.metrics import VERTICALS, compute_macro_f1

train, val = load()
out = Path("artifacts/pair")
out.mkdir(exist_ok=True,parents=True)


def prepare(df: pd.DataFrame, aug: bool=False, fit: bool=False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = []
    g = []
    ts = []
    labels = []
    for i, r in enumerate(df.itertuples()):
        p, t = r.payload, r.target
        if aug:
            a = rewrite(p, t)
            if not a:
                continue
            p, t = a
        spans, x, _ = money_features(json.loads(p))
        if not x or (fit and t != "NONE" and not any(s.text == t for s in spans)):
            continue
        extra = [len(x), *[r.vertical == v for v in VERTICALS]]
        for features, text in [
            ([0.0] * len(x[0]), "NONE"),
            *zip(x, [s.text for s in spans]),
        ]:
            X.append([*features, text == "NONE", *extra])
            ts.append(text)
            labels.append(int(text == t))
            g.append(i)
    return (
        np.asarray(X, np.float32),
        np.array(g),
        np.array(ts, dtype=object),
        np.array(labels),
    )


a, b, _, y = prepare(train, fit=True)
u, v, _, w = prepare(train, True, True)
x, g, ts, _ = prepare(val)
print(len(train), len(np.unique(v)), len(val), flush=True)
report = {}
for aug in [False, True]:
    results = []
    for seed in [42, 723, 2026]:
        model = CatBoostRanker(
            loss_function="PairLogit",
            iterations=250,
            learning_rate=0.075,
            depth=6,
            random_seed=seed,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
        )
        if aug:
            model.fit(np.vstack([a, u]), np.r_[y, w], group_id=np.r_[b, v + len(train)])
        else:
            model.fit(a, y, group_id=b)
        results.append(model.predict(x))
        print(aug, seed, flush=True)
    for label, s in zip(["42", "723", "2026", "mean"], results + [np.mean(results, 0)]):
        pred = val[["chat_id"]].copy()
        ans = ["NONE"] * len(val)
        for idx in np.split(np.arange(len(g)), np.flatnonzero(np.diff(g)) + 1):
            ans[g[idx[0]]] = ts[idx[s[idx].argmax()]]
        pred["target_price"] = ans
        key = ("aug" if aug else "base") + "_" + label
        report[key] = compute_macro_f1(val, pred)
        print(key, report[key]["macro_f1"], flush=True)
        if label == "mean":
            pred.to_csv(out / (key + ".csv"), index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
