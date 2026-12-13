"""Объединение прогнозов моделей и классификатора наличия цены."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from common import load
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/v3"
sys.path.insert(0, str(ROOT / "cascade"))
from data import CATEGORIES, NONE, metrics, read, write  # noqa: E402


def scores(file, sig, split, n):
    with np.load(file, allow_pickle=False) as z:
        x = z[split]
        if str(z["signature"]) != sig or x.shape != (n,) or not np.isfinite(x).all():
            raise ValueError(f"Wrong split, signature or scores: {file}")
        return x


def matrix(ds, raw, presence, extra):
    rows, _, _, bounds = ds
    xx = []
    owners = []
    texts = []
    for i, r in enumerate(rows):
        a, b = bounds[i : i + 2]
        if a == b:
            continue
        opts = {}
        for j, (m, start, end) in enumerate(r["spans"]):
            text = r["messages"][m]["text"][start:end]
            opts.setdefault(text, []).append(j)
        orig = raw[i]
        old = dict(zip(orig["options"], orig["scores"], strict=True))
        if not all(r["messages"][m]["text"][s:e] in old for m, s, e in r["spans"][: r["old"]]):
            raise ValueError("Base candidates changed")

        values = []
        for text, idx in opts.items():
            legacy = old.get(text) if idx[0] < r["old"] else None
            values.append(
                [
                    *(legacy if legacy is not None else [0.0, 0.0]),
                    *[float(x[a:b][idx].max()) for x in extra],
                ]
            )
        values = np.array(values)
        for k, (text, idx) in enumerate(opts.items()):
            other = np.delete(values, k, axis=0)
            margin = values[k] - other.max(0) if len(other) else np.zeros(values.shape[1])
            xx.append(
                [
                    *values[k],
                    *np.clip(margin, -6, 6),
                    float(idx[0] >= r["old"]),
                    np.log1p(len(opts)),
                    np.log1p(len(text)),
                    logit(np.clip(presence[i], 0.001, 0.999)),
                    *[int(r["category"] == v) for v in CATEGORIES],
                ]
            )
            owners.append(i)
            texts.append(text)
    return np.array(xx), np.array(owners), texts


def stack(val, test, vc, tc):
    x, owners, texts = val
    y = np.array([vc[i].target == t for i, t in zip(owners, texts, strict=True)])
    strata = [c.category + str(c.target != NONE) for c in vc]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=723)
    result = np.zeros(len(y))

    def fit(mask):
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.15, solver="liblinear", random_state=723)
        )
        return clf.fit(x[mask], y[mask])

    for _, hold in cv.split(strata, strata, [str(c.group) for c in vc]):
        mask = np.isin(owners, hold)
        result[mask] = fit(~mask).predict_proba(x[mask])[:, 1]
    final = fit(np.ones(len(y), bool))

    def best(mat, prob, cs):
        ans = [(NONE, 0.0) for _ in cs]
        for i, t, z in zip(mat[1], mat[2], prob, strict=True):
            if z > ans[i][1]:
                ans[i] = (t, float(z))
        return ans

    return best(val, result, vc), best(test, final.predict_proba(test[0])[:, 1], tc)


def structured(row, price, p):
    """Использовать однозначный фрагмент с уточнёнными границами."""
    if p < 0.8:
        return price
    choices = set()
    for i, a, b in row["spans"][row["old"] :]:
        text = row["messages"][i]["text"][a:b]
        if re.search(r"[-–—\r\n]", text):
            continue
        if price == NONE:
            if p < 0.90:
                continue

            if re.fullmatch(
                r"(?:миллион(?:а|ов)?|тысяч[аиу]?|тыс\.?)\s+\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:млн\.?|миллион[аов]*)\s*\d{1,3}(?:\s*(?:тыс|тыщ|т))?|\d+(?:[.,]\d+)?\s*\+\s*\d{3,}|\d+ть",
                text,
                re.I,
            ):
                choices.add(text)
        elif re.fullmatch(r"\d+(?:[.,]\d+)?", price) and text.startswith(price):
            if re.fullmatch(
                r"\s*(?:в\s+месяц|\+\s*ку|тыш|тиш|ть|косар[ья])", text[len(price) :], re.I
            ):
                choices.add(text)
    return choices.pop() if len(choices) == 1 else price


def consensus(rows, models, prices, offers):
    """Проверить согласованность независимых энкодеров."""
    result = prices.copy()
    offset = 0
    for i, row in enumerate(rows):
        spans = row["spans"]
        end = offset + len(spans)
        if spans:
            choices = []
            for values in models:
                j = int(values[offset:end].argmax())
                m, a, b = spans[j]
                choices.append((row["messages"][m]["text"][a:b], values[offset + j]))
            price = choices[0][0]
            if all(t == price and logit >= 1.0 for t, logit in choices):
                if prices[i] == NONE and offers[i] >= 0.5:
                    result[i] = price
                elif prices[i] != NONE and len(choices) >= 2:
                    result[i] = price
        offset = end
    return result


def policies(base, raw, presence, best, rows, models):
    yield "previous", base
    improved = [structured(r, y, p) for r, y, p in zip(rows, base, presence, strict=True)]
    yield "structured", improved
    if models:
        yield "neural_agreement", consensus(rows, models, improved, presence)
    gate = []
    full = []
    conservative = []
    rank = []
    for price, r, p, (t, confidence) in zip(base, raw, presence, best, strict=True):
        winner = price
        if len(r["options"]) > 1 and r["risk"] >= 0.90:
            if p < 0.1:
                winner = NONE
            elif p >= 0.75 and price == NONE and max(r["p"][1:]) > 0:
                winner = list(r["options"])[1 + int(np.argmax(r["p"][1:]))]
        gate.append(winner)
        full.append(t if confidence >= 0.4 else NONE)

        pick = price
        if price == NONE and p >= 0.65 and confidence >= 0.55:
            pick = t
        elif price != NONE and p < 0.08 and confidence < 0.15:
            pick = NONE
        elif price != NONE and confidence >= 0.80 and t != price:
            pick = t
        conservative.append(pick)
        rank.append(t if price != NONE and confidence >= 0.65 else price)
    yield "gate", gate
    yield "stack", full
    yield "conservative", conservative
    yield "rerank", rank


    yield (
        "recover",
        [
            t if y == NONE and conf >= 0.6 and p >= 0.6 else y
            for y, (t, conf), p in zip(improved, best, presence, strict=True)
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=ROOT / "artifacts/foundation")
    parser.add_argument("--gpu", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    run = args.project / (args.project / "latest.txt").read_text().strip()
    folder = OUT / ("cpu" if not args.gpu else "plus_" + "_".join(x.stem for x in args.gpu))
    folder.mkdir(exist_ok=True, parents=True)
    data, sig = load(OUT / "input")
    mats = []
    splits = []
    if len(set(x.resolve() for x in args.gpu)) != len(args.gpu):
        raise ValueError("duplicate cache")
    for split, ds in zip(("val", "test"), data[1:], strict=True):
        chats = read(ROOT / "data/raw", split)
        raw = json.loads((run / f"{split}.json").read_text())
        with (ROOT / "artifacts/rank_local" / run.name / f"{split}_selected.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            base = list(csv.DictReader(f))
        for row, c, r, b in zip(ds[0], chats, raw, base, strict=True):
            if not (
                c.id == row["id"] == r["id"] == b["chat_id"]
                and c.messages == row["messages"]
                and c.category == r["category"]
            ):
                raise ValueError("Incompatible inputs")
        presence = scores(OUT / "presence.npz", sig, split, len(chats))
        extra = [scores(f, sig, split, len(ds[1])) for f in [OUT / "expanded.npz", *args.gpu]]
        mats.append(matrix(ds, raw, presence, extra))
        splits.append((split, chats, [b["target_price"] for b in base], raw, presence, extra[1:]))
    outputs = stack(*mats, splits[0][1], splits[1][1])
    results = {}
    for (split, chats, base, raw, presence, models), best in zip(splits, outputs, strict=True):
        for name, preds in policies(
            base, raw, presence, best, data[1 if split == "val" else 2][0], models
        ):
            write(folder / f"{split}_{name}.csv", chats, preds)
            if split == "val":
                report = metrics(chats, preds)
                report["fixed"] = sum(
                    y != c.target == z for c, y, z in zip(chats, base, preds, strict=True)
                )
                report["broken"] = sum(
                    y == c.target != z for c, y, z in zip(chats, base, preds, strict=True)
                )
                results[name] = report
                print(
                    name,
                    round(report["macro"], 6),
                    [round(report[v]["f1"], 5) for v in CATEGORIES],
                    report["fixed"],
                    report["broken"],
                )
            else:
                results[name]["changes_test"] = sum(
                    a != b for a, b in zip(base, preds, strict=True)
                )
    chosen = max(results, key=lambda k: results[k]["macro"])
    (folder / "report.json").write_text(json.dumps(results, indent=2))
    (folder / "answer.csv").write_bytes((folder / f"test_{chosen}.csv").read_bytes())
    print(
        "Best on val",
        chosen,
        "test changes",
        results[chosen]["changes_test"],
        folder / "answer.csv",
    )


if __name__ == "__main__":
    main()
