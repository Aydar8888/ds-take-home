"""Сравнение вариантов каскада на фиксированных прогнозах."""

import json
import re
from pathlib import Path

import numpy as np
from repeat import (
    CATEGORIES,
    DEST,
    NONE,
    OUT,
    ROOT,
    fit,
    load,
    metrics,
    prepare,
    variants,
    write,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

RESULT = OUT / "round2"
REFERENCE = ROOT / "artifacts/v3/repeat/answer.csv"


ASK = re.compile(r"бюджет|на какую сумму|сколько готовы|сколько предлагаете|ваш[аиу]? цен", re.I)
RATE = re.compile(r"\s*(?:/|за\s+)(?:кг|килограмм|час|метр|день|сутки|штук\w*)\b", re.I)


def supported(messages, span):
    """Проверить, что ставка за единицу выражает предложение."""
    for i, m in enumerate(messages):
        if m["side"] or span not in m["text"]:
            continue
        before, _, after = m["text"].partition(span)
        if not RATE.match(after):
            return True
        if re.search(r"готов[аы]?|бюджет|предлагаю|могу заплатить", before, re.I):
            return True
        if i and messages[i - 1]["side"] and ASK.search(messages[i - 1]["text"]):
            return True
    return False


def compare(d, margin, best):
    base = variants(d, margin, best)["routed"]
    out = {
        name: base.copy()
        for name in ("base", "recover", "reject", "services", "transport", "combined", "context")
    }
    for i, (c, (span, q), price, old, m, rec) in enumerate(
        zip(d.cs, best, base, d.dec, margin, d.raw, strict=True)
    ):
        if c.category == "Services":
            new = price
            if price == NONE and span == old != NONE and m >= 0 and q >= 0.30:
                new = span
                out["recover"][i] = new
            if (
                price != NONE
                and price in rec["options"]
                and price == list(rec["options"])[1 + np.argmax(rec["p"][1:])]
            ):

                if old == NONE:
                    new = NONE
                    out["reject"][i] = NONE
            out["context"][i] = (
                new if price != NONE or new == NONE or supported(c.messages, new) else price
            )
            out["services"][i] = new
            out["combined"][i] = new
        if c.category == "Transport":
            new = price
            if price == NONE and q >= 0.70 and span in [x[0] for x in d.nn[i]]:
                new = span
            if price != NONE and q < 0.10 and d.presence[i] < 0.25:
                new = NONE
            out["transport"][i] = new
            out["combined"][i] = new
    return out


def main():
    RESULT.mkdir(exist_ok=True, parents=True)
    project = ROOT / "artifacts/foundation"
    data, sig = load(OUT / "input")
    v, d = [prepare(k, z, sig, project) for k, z in zip(("val", "test"), data[1:], strict=True)]
    strata = [c.category + str(c.target != NONE) for c in v.cs]
    groups = [str(c.group) for c in v.cs]
    reports = {}
    for seed in [0, *range(810, 820)]:
        folds = (
            StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(strata, strata, groups)
            if seed
            else StratifiedKFold(5, shuffle=True, random_state=723).split(strata, strata)
        )
        pred = compare(v, *fit(v, v, folds))
        for k, pr in pred.items():
            score = metrics(v.cs, pr)
            reports.setdefault(k, []).append(
                [score["macro"], *[score[c]["f1"] for c in CATEGORIES]]
            )
            if seed == 0:
                write(RESULT / f"val_{k}.csv", v.cs, pr)
        if seed == 0:
            if (RESULT / "val_base.csv").read_bytes() != (DEST / "val_routed.csv").read_bytes():
                raise ValueError("Validation baseline mismatch")
    test = compare(d, *fit(v, d, [(np.arange(len(v.cs)), np.arange(len(d.cs)))]))
    for k, pr in test.items():
        write(RESULT / f"test_{k}.csv", d.cs, pr)
        stats = np.array(reports[k])
        delta = stats[1:, 0] - np.array(reports["base"])[1:, 0]
        print(
            k,
            stats[0].round(5),
            round(stats[1:, 0].mean(), 6),
            int(sum(delta > 0)),
            sum(a != b for a, b in zip(test["base"], pr, strict=True)),
        )
    if (RESULT / "test_base.csv").read_bytes() != REFERENCE.read_bytes():
        raise ValueError("Stepik baseline mismatch")
    write(RESULT / "answer.csv", d.cs, test["context"])
    (RESULT / "scores.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
