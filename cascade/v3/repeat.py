"""Повторная калибровка на отложенных фолдах."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from combine import CATEGORIES, NONE, OUT, ROOT, matrix, metrics, read, scores, structured, write
from common import load
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import calibration as cal  # isort: skip
from intent import refine as intent
from rank_local import refine

COLAB = OUT / "colab"
DEST = OUT / "repeat"
SEEDS = (723, 42, 123, 2026, 505, 71, 234, 967, 141, 19)


def prepare(split, ds, sig, project):
    rows, _, _, bounds = ds
    run = project / (project / "latest.txt").read_text().strip()
    raw = json.loads((run / f"{split}.json").read_text())
    cs = read(ROOT / "data/raw", split)
    for c in cs:
        c.vertical = c.category
    ranks = json.loads(
        (ROOT / "artifacts/rank_local" / run.name / f"{split}_rank.json").read_text()
    )
    specialist = json.loads((ROOT / "artifacts/intent" / run.name / "scores.json").read_text())
    presence = scores(OUT / "presence.npz", sig, split, len(cs))
    models = [
        scores(f, sig, split, bounds[-1])
        for f in (OUT / "expanded.npz", COLAB / "rubase_723.npz", COLAB / "xlmr_723.npz")
    ]
    x, owner, text = matrix(ds, raw, presence, models)
    labels = np.array([cs[i].target == t for i, t in zip(owner, text, strict=True)])
    old = []
    nn = []
    dec = []
    for i, (r, c, h) in enumerate(zip(rows, cs, raw, strict=True)):
        if r["id"] != c.id or h["id"] != c.id or r["messages"] != c.messages:
            raise ValueError(c.id)
        opts = h["options"]
        for m, a, b in r["spans"][: r["old"]]:
            old.append(SimpleNamespace(text=c.messages[m]["text"][a:b]))
        a, b = bounds[i : i + 2]

        def choice(z, a=a, b=b, r=r, c=c):
            if a == b:
                return NONE, -99.0
            j = z[a:b].argmax()
            m, left, right = r["spans"][j]
            return c.messages[m]["text"][left:right], z[a + j]

        nn.append([choice(z) for z in models[1:]])
        top = 1 + int(np.argmax(h["p"][1:])) if r["old"] else 0
        val = list(opts)[top]
        if c.category == "Services":
            val = intent(c, dict(h, winner=top, risk=1.0), specialist.get(c.id, {}), "intent")
        dec.append(refine(c, h, val, ranks[c.id], "selected"))
    legacy = SimpleNamespace(chats=cs, spans=old, offsets=np.cumsum([0] + [r["old"] for r in rows]))
    parts = []
    for name in ("tree", "rubert"):
        with np.load(project / "artifacts" / (name + ".npz")) as z:
            parts.append(z[split])
    if not all(len(a) == len(old) for a in parts):
        raise ValueError("Wrong legacy scores")
    features = cal.confidence_features(legacy, 0.75 * parts[0] + 0.25 * parts[1], parts, CATEGORIES)
    for i, h in enumerate(raw):
        if rows[i]["old"] and features[0][i] != list(h["options"])[1 + np.argmax(h["p"][1:])]:
            raise ValueError("Old scores changed")
    return SimpleNamespace(
        cs=cs,
        rows=rows,
        features=features,
        presence=presence,
        nn=nn,
        dec=dec,
        raw=raw,
        specialist=specialist,
        x=x,
        owner=owner,
        text=text,
        y=labels,
    )


def fit(v, d, folds):
    raw = np.zeros(len(d.cs))
    span = np.zeros(len(d.owner))
    for train, hold in folds:
        est = cal.fit_confidence(v.features, v.cs, train)
        cuts = cal.expected_cutoffs(v.cs, v.features, est(v.features), train, CATEGORIES)
        raw[hold] = est(d.features)[hold] - np.array([cuts[d.cs[i].category] for i in hold])
        a = np.isin(v.owner, train)
        b = np.isin(d.owner, hold)
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.15, solver="liblinear", random_state=723)
        )
        clf.fit(v.x[a], v.y[a])
        span[b] = clf.predict_proba(d.x[b])[:, 1]
    best = [(NONE, 0.0) for _ in d.cs]
    for i, t, p in zip(d.owner, d.text, span, strict=True):
        if p > best[i][1]:
            best[i] = (t, p)
    return raw, best


def variants(d, margin, best):
    result = []
    for c, m, price, row, p, nn, (t, q) in zip(
        d.cs, margin, d.dec, d.rows, d.presence, d.nn, best, strict=True
    ):
        base = price if m >= (-0.05 if c.category == "Services" else 0.0) else NONE
        base = structured(row, base, p)
        (ru, rs), (xl, xs) = nn

        def fill(top, score, base=base, p=p):
            return top if base == NONE and p >= 0.5 and score >= 1 else base

        colab = fill(xl, xs)
        values = {
            "cpu": base,
            "colab": colab,
            "rubase": fill(ru, rs),
            "stack": t if q >= 0.4 else NONE,
        }
        for w in (0.25, 0.5, 0.75):

            preferred = base if base != NONE else t
            score = m + (0.05 if c.category == "Services" else 0.0)
            support = q if preferred == t else 0
            values[f"blend{w}"] = preferred if (1 - w) * score + w * (support - 0.4) >= 0 else NONE
        values["confirm"] = t if base == NONE and q > 0.5 and t in (ru, xl) else base
        values["rescue"] = t if base == NONE and q > 0.5 and t in (ru, xl) else colab
        values["agree"] = t if base == NONE and t == ru == xl and q > 0.35 else colab
        values["cautious"] = NONE if colab != NONE and q < 0.15 and max(rs, xs) < 0 else colab
        values["both"] = (
            NONE if colab != NONE and q < 0.15 and max(rs, xs) < 0 else values["rescue"]
        )
        route = {"Goods": "stack", "Transport": "cautious", "Realty": "both", "Services": "stack"}
        values["routed"] = values[route[c.category]]
        selected = values["routed"]
        rec = d.raw[len(result)]
        if c.category == "Services" and selected != NONE and selected in rec["options"]:
            k = list(rec["options"]).index(selected)
            one_hot = [int(i == k) for i in range(len(rec["options"]))]
            selected = intent(
                c, dict(rec, p=one_hot, winner=k, risk=1.0), d.specialist.get(c.id, {}), "intent"
            )
        if (
            c.category == "Goods"
            and price != NONE
            and selected != NONE
            and (selected in price or price in selected)
        ):
            selected = price
        values["guarded"] = structured(row, selected, p)
        result.append(values)
    return {k: [r[k] for r in result] for k in result[0]}


def main() -> None:
    DEST.mkdir(exist_ok=True)
    ds, sig = load(OUT / "input")
    proj = ROOT / "artifacts/foundation"
    v, d = [prepare(k, z, sig, proj) for k, z in zip(("val", "test"), ds[1:], strict=True)]
    strata = [c.category + str(c.target != NONE) for c in v.cs]
    groups = [str(c.group) for c in v.cs]
    summary = {}
    for seed in (0, *SEEDS):
        folds = (
            StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(strata, strata, groups)
            if seed
            else StratifiedKFold(5, shuffle=True, random_state=723).split(strata, strata)
        )
        preds = variants(v, *fit(v, v, folds))
        for k, pr in preds.items():
            s = metrics(v.cs, pr)
            summary.setdefault(k, []).append([s["macro"], *[s[c]["f1"] for c in CATEGORIES]])
            if not seed:
                write(DEST / f"val_{k}.csv", v.cs, pr)
    test = variants(d, *fit(v, d, [(np.arange(len(v.cs)), np.arange(len(d.cs)))]))
    for k, pr in test.items():
        write(DEST / f"test_{k}.csv", d.cs, pr)
        r = np.array(summary[k])
        print(
            k,
            round(r[0, 0], 6),
            np.round(r[1:].mean(0), 5),
            sum(a != b for a, b in zip(test["colab"], pr, strict=True)),
        )
    if (COLAB / "answer.csv").exists() and (DEST / "test_colab.csv").read_bytes() != (COLAB / "answer.csv").read_bytes():
        raise ValueError("Colab mismatch")
    (DEST / "answer.csv").write_bytes((DEST / "test_routed.csv").read_bytes())
    (DEST / "scores.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
