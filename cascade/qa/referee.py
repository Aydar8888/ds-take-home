import json
import re
from pathlib import Path

import numpy as np
from blend import CATEGORIES, NONE, SCORES, load_csv, metrics, read, upper, write
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

root = Path(__file__).resolve().parents[2]
out = root / "artifacts/referee"
v4 = root / "artifacts/v4"


def build(split):
    cs = read(root / "data/raw", split)
    base = load_csv(v4 / f"{split}_goods.csv", cs)
    q = [json.loads((out / f"{split}_{k}.json").read_text()) for k in (1, 2)]
    assert all(set(d) == {c.id for c in cs} for d in q)
    assert [
        r["id"] for r in json.loads((root / f"artifacts/v3/input/{split}.json").read_text())
    ] == [c.id for c in cs]
    tree = [{} for c in cs]
    with np.load(v4 / ("dev" if split == "val" else "final") / "stack.npz") as f:
        for i, t, w, x in zip(f["owner"], f["texts"], f["weighted"], f["features"], strict=True):
            tree[i][t] = [w, *x[:4], *x[10:]]
    X = []
    owners = []
    texts = []
    for i, (c, y) in enumerate(zip(cs, base, strict=True)):
        ds = [d[c.id] for d in q]
        tops = [max(d, key=d.get, default=NONE) for d in ds]
        u = tree[i]
        for t in dict.fromkeys([y, *tops]):
            if t == NONE:
                continue
            msgs = [m["text"].lower() for m in c.messages if not m["side"] and t in m["text"]]
            assert msgs
            s = " ".join(msgs)
            z = [
                y == t,
                y == NONE,
                len(t),
                len(c.messages),
                len(msgs),
                len(re.findall(r"\d+", s)),
                bool(re.search(r"готов|бюджет|забер|возьму|за |торг|уступ", s)),
                *[c.category == k for k in CATEGORIES],
            ]
            for d, a in zip(ds, tops, strict=True):
                best = d.get(a, -20)
                z.extend(
                    [
                        a == t,
                        d.get(t, -20),
                        best,
                        best - max((v for k, v in d.items() if k != a), default=-20),
                        d.get(y, -20) if y != NONE else 0,
                    ]
                )
            z.extend(u.get(t, [-10] * 11))
            z.extend([max((v[0] for v in u.values()), default=-10), u.get(y, [-10])[0]])
            X.append(z)
            owners.append(i)
            texts.append(t)
    return cs, base, np.array(X, float), np.array(owners), np.array(texts)


def predict(cs, b, o, t, p, cut):
    a = list(b)
    best = np.full(len(cs), -1.0)
    for i, s, v in zip(o, t, p, strict=True):
        if v > best[i]:
            best[i] = v
            a[i] = s if v >= cut else NONE
    return a


def main():
    cs, b, x, o, t = build("val")
    ts, h, z, u, w = build("test")
    gold = np.array([c.target for c in cs])
    y = (gold[o] == t).astype(int)
    print(
        "base",
        metrics(cs, b),
        "oracle",
        metrics(
            cs, [g if g in opts else NONE for g, opts in zip(gold, options(cs, o, t), strict=True)]
        )["macro"],
    )
    groups = {}
    ids = np.array([groups.setdefault(c.group, len(groups)) for c in cs])
    strata = [""] * len(groups)
    for j, c in zip(ids, cs, strict=True):
        strata[j] = c.category + str(c.target != NONE)

    def fit(mask, seed):
        return CatBoostClassifier(
            depth=4,
            iterations=165,
            learning_rate=0.06,
            l2_leaf_reg=4,
            random_seed=seed,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
        ).fit(x[mask], y[mask])

    pp = []
    pt = []
    report = {}
    for seed in range(5):
        p = np.zeros(len(o))
        for tr, _va in StratifiedKFold(5, shuffle=True, random_state=723 + seed).split(
            strata, strata
        ):
            mask = np.isin(ids[o], tr)
            p[~mask] = fit(mask, seed).predict_proba(x[~mask])[:, 1]
        pp.append(p)
        pt.append(fit(np.ones(len(y), bool), seed).predict_proba(z)[:, 1])
        print(
            seed,
            [
                round(metrics(cs, predict(cs, b, o, t, p, k))["macro"], 6)
                for k in [0.35, 0.4, 0.45, 0.5]
            ],
        )
    old = load_csv(root / "artifacts/v3/repeat/answer.csv", ts)
    for cut in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        a = predict(cs, b, o, t, np.mean(pp, 0), cut)
        ans = predict(ts, h, u, w, np.mean(pt, 0), cut)
        if cut < 0.35:
            a = [v if y == NONE else y for y, v in zip(b, a, strict=True)]
            ans = [v if y == NONE else y for y, v in zip(h, ans, strict=True)]
            cut = f"add_{cut}"
        r = metrics(cs, a)
        ceiling = 0.886465
        for cat in CATEGORIES:
            pairs = [
                (prev, v) for prev, v, c in zip(old, ans, ts, strict=True) if c.category == cat
            ]
            ceiling += (
                upper(
                    len(pairs),
                    sum(prev != NONE for prev, v in pairs),
                    sum(prev == NONE != v for prev, v in pairs),
                    sum(prev != NONE == v for prev, v in pairs),
                    sum(prev != v and NONE not in (prev, v) for prev, v in pairs),
                    SCORES[cat],
                )
                / 4
            )
        r.update(ceiling=ceiling, changes=sum(prev != v for prev, v in zip(old, ans, strict=True)))
        print(cut, r["macro"], r["Services"]["f1"], ceiling, r["changes"])
        report[str(cut)] = r
        write(out / f"val_{cut}.csv", cs, a)
        write(out / f"test_{cut}.csv", ts, ans)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    np.savez(out / "scores.npz", val=pp, test=pt)


def options(cs, o, t):
    sets = [set() for c in cs]
    for i, v in zip(o, t, strict=True):
        sets[i].add(v)
    return sets


if __name__ == "__main__":
    main()
