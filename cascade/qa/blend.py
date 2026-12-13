import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bound import SCORES, upper
from data import CATEGORIES, NONE, metrics, read, write


def choices(cs, base, d):
    result = [base, []] + [[] for _ in range(5)]
    for c, y in zip(cs, base, strict=True):
        scores = d[c.id]
        t = max(scores, key=scores.get, default=NONE)
        s = scores.get(t, -100)
        margin = s - scores.get(y, -100)
        result[1].append(t if s > 0 else NONE)
        for row, (add, drop, replace) in zip(
            result[2:],
            [(3, -4, 4), (1, -2, 2), (2, -1000, 1000), (1000, -3, 1000), (1000, -1000, 3)],
            strict=True,
        ):
            p = y
            if y == NONE and s > add:
                p = t
            elif y != NONE and s < drop:
                p = NONE
            elif y != NONE and s > 1 and margin > replace:
                p = t
            row.append(p)
    return np.array(result, dtype=object)


def load_csv(path, cs):
    with path.open(newline="") as f:
        d = {r["chat_id"]: r["target_price"] for r in csv.DictReader(f)}
    assert len(d) == len(cs)
    return [d[c.id] for c in cs]


def main(out):
    inp = Path("input")
    val, test = [read(inp, s) for s in ("val", "test")]
    tables = []
    for name, cs in zip(("val", "test"), (val, test), strict=True):
        d = json.loads((out / f"{name}_2.json").read_text())
        assert set(d) == {c.id for c in cs}
        tables.append(choices(cs, load_csv(inp / f"{name}_goods.csv", cs), d))
    x, z = tables
    gold = np.array([c.target for c in val])
    cats = np.array([c.category for c in val])
    groups = [str(c.group) for c in val]
    strata = [c.category + str(c.target != NONE) for c in val]

    def select(ix):
        policy = {}
        for cat in CATEGORIES:
            ids = ix[cats[ix] == cat]
            y = gold[ids]
            p = x[:, ids]
            f = (
                2
                * ((p == y) & (p != NONE)).sum(1)
                / np.maximum(1, (p != NONE).sum(1) + (y != NONE).sum())
            )
            policy[cat] = int(np.argmax(f - [0, 0.005, 0.003, 0.003, 0.003, 0.003, 0.003]))
        return policy

    report = {}
    for i, name in enumerate(["base", "qa", "strict", "balanced", "add", "drop", "replace"]):
        report[name] = metrics(val, x[i])
    report["oracle_two_answers"] = metrics(
        val, [t if t in (a, b) else a for a, b, t in zip(*x[:2], gold, strict=True)]
    )
    scores = []
    for seed in range(10):
        pred = x[0].copy()
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed + 723).split(
            gold, strata, groups
        ):
            policy = select(tr)
            for j in va:
                pred[j] = x[policy[cats[j]], j]
        scores.append(metrics(val, pred)["macro"])
    policy = select(np.arange(len(val)))
    answer = [z[policy[c.category], i] for i, c in enumerate(test)]
    old = load_csv(inp / "reference.csv", test)
    ceiling = 0.886465
    changes = {}
    for cat in CATEGORIES:
        pairs = [(a, b) for a, b, c in zip(old, answer, test, strict=True) if c.category == cat]
        added = sum(a == NONE != b for a, b in pairs)
        removed = sum(a != NONE == b for a, b in pairs)
        changed = sum(a != b and NONE not in (a, b) for a, b in pairs)
        changes[cat] = [added, removed, changed]
        ceiling += (
            upper(
                len(pairs), sum(a != NONE for a, b in pairs), added, removed, changed, SCORES[cat]
            )
            / 4
        )
    print({k: round(v["macro"], 6) for k, v in report.items()})
    stats = dict(
        mean=float(np.mean(scores)),
        min=min(scores),
        max=max(scores),
        policy=policy,
        changes=changes,
        optimistic_ceiling=ceiling,
    )
    print(stats)
    report["selection"] = stats
    write(out / "answer.csv", test, answer)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
