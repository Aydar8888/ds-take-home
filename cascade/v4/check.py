"""Проверка формата CSV и оценка границ изменения метрики."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/v4"
SCORES = {"Goods": 0.944, "Transport": 0.925, "Realty": 0.896, "Services": 0.781}


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def upper(n, p, added, removed, swapped, f):
    if added + removed + swapped == 0:
        return 0.0


    best = -1.0
    for tp in range(p + 1):
        for t in range(tp, n + 1):
            if not p + t:
                continue
            old = 2 * tp / (p + t)
            if abs(old - f) > 0.000500001:
                continue
            newp = p + added - removed
            newtp = min(t, newp, tp + added + swapped)
            best = max(best, 2 * newtp / max(1, t + newp) - old)
    return best


def main():
    base = ROOT / "artifacts/v3/repeat/answer.csv"
    if base.read_bytes() != (OUT / "test_submitted.csv").read_bytes():
        raise ValueError("Wrong reference")
    data = load(ROOT / "data/raw/test.csv")
    new = load(OUT / "test_goods.csv")
    counts = {v: [0] * 5 for v in SCORES}
    ids = set()
    for r, b, a in zip(data, load(base), new, strict=True):
        if (
            list(a) != ["chat_id", "target_price"]
            or r["chat_id"] in ids
            or r["chat_id"] != a["chat_id"]
            or a["chat_id"] != b["chat_id"]
        ):
            raise ValueError("Invalid IDs or header")
        ids.add(a["chat_id"])
        old, price = b["target_price"], a["target_price"]
        if (
            not price
            or price != "NONE"
            and not any(
                not m["side"] and price in (m["text"] or "") for m in json.loads(r["payload"])
            )
        ):
            raise ValueError(a["chat_id"])
        x = counts[r["vertical"]]
        x[0] += 1
        x[1] += old != "NONE"
        if old != price:
            x[2 if old == "NONE" else 3 if price == "NONE" else 4] += 1
    report = dict(
        rows=len(ids),
        counts=counts,
        optimistic_macro_ceiling=0.886465
        + sum(upper(*v, SCORES[k]) for k, v in counts.items()) / 4,
    )
    print(report)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    (OUT / "answer.csv").write_bytes((OUT / "test_goods.csv").read_bytes())


if __name__ == "__main__":
    main()
