"""Условное ранжирование цен по размеченным примерам train."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from data import CATEGORIES, NONE, ROOT, metrics, read, write




def build(chats):
    import solution as s
    ds = s.prepare([s.Chat(c.id, c.category, c.messages, c.target) for c in chats])
    lexical = np.zeros(len(ds.spans))
    pool = s.tree_pool(ds, lexical)
    return ds, pool


def train_model(chats, out):
    from catboost import CatBoostRanker
    positive = [c for c in chats if c.target != NONE]
    ds, pool = build(positive)
    keep = []
    for a, b in zip(ds.offsets[:-1], ds.offsets[1:], strict=True):
        if 0 < ds.labels[a:b].sum() < b - a:
            keep.extend(range(a, b))
    pool = pool.slice(keep)
    pool.set_group_id(ds.groups[keep].astype(int))
    print("Ranking rows", len(keep), flush=True)
    model = CatBoostRanker(
        iterations=350,
        depth=6,
        learning_rate=0.06,
        loss_function="PairLogit",
        random_seed=723,
        thread_count=5,
        verbose=100,
        allow_writing_files=False,
    )
    model.fit(pool)
    model.save_model(str(out / "pair.cbm"))
    return model


def predict(model, chats):
    ds, pool = build(chats)
    scores = model.predict(pool, thread_count=4)
    result = []
    for a, b in zip(ds.offsets[:-1], ds.offsets[1:], strict=True):
        row = {}
        for j in range(a, b):
            text = ds.spans[j].text
            row[text] = max(row.get(text, -np.inf), float(scores[j]))
        result.append(row)
    return result


TAIL = re.compile(
    r"(?:[.,]\d+)?(?:[ \u00a0\u202f]*(?:руб(?:ль|ля|лей)?|₽|тыщ|тр|т\.р\.?)(?!\w))?", re.I
)


def extend(chat, record, price):
    positions = record["options"].get(price, [])
    if not positions:
        return price
    expanded = set()
    for i, start, end in positions:
        text = chat.messages[i]["text"]
        if text[start:end] != price or chat.messages[i]["side"]:
            raise ValueError(chat.id)
        tail = text[end:]
        if price[-1].isdigit():
            suffix = TAIL.match(tail).group()
            if suffix.startswith((".", ",")) and re.search(r"\d[.,]\d", price):
                suffix = ""
        else:
            suffix = ""
        if chat.category == "Realty":
            unit = re.match(r"/мес\b", tail[len(suffix) :], re.I)
            if unit:
                suffix += unit.group()
        if not suffix:
            continue
        expanded.add(price + suffix)
    return expanded.pop() if len(expanded) == 1 else price


def refine(c, rec, price, rank, mode):
    if price == NONE or mode == "base":
        return price

    if mode == "selected":
        mode = "combined" if c.category == "Goods" else "edges"
    options = list(rec["options"])
    if mode in ("vote", "combined") and price in rank:
        alternative = max(rank, key=rank.get)
        support = [options[i] for i in rec["votes"] if i > 0]
        if alternative in support and rank[alternative] > rank[price]:
            price = alternative
    if mode in ("edges", "combined"):
        price = extend(c, rec, price)
    return price


def evaluate(run, out, split, chats, scores):
    records = json.loads((run / f"{split}.json").read_text())
    with (ROOT / "artifacts/intent" / run.name / f"{split}_intent.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    if not all(
        c.id == r["id"] == b["chat_id"] for c, r, b in zip(chats, records, rows, strict=True)
    ):
        raise ValueError("IDs changed. Rebuild the base and intent runs.")
    base = [r["target_price"] for r in rows]
    report = {}
    for mode in ("base", "vote", "edges", "combined", "selected"):
        preds = [
            refine(c, r, y, rank, mode)
            for c, r, y, rank in zip(chats, records, base, scores, strict=True)
        ]
        write(out / f"{split}_{mode}.csv", chats, preds)
        changes = [
            {"chat_id": c.id, "category": c.category, "old": y, "new": z}
            for c, y, z in zip(chats, base, preds, strict=True)
            if y != z
        ]
        info = {"changes": changes}
        if split == "val":
            res = metrics(chats, preds)
            info["metrics"] = res
            info["fixed"] = sum(
                a != c.target == b for c, a, b in zip(chats, base, preds, strict=True)
            )
            info["broken"] = sum(
                a == c.target != b for c, a, b in zip(chats, base, preds, strict=True)
            )
            print(
                mode,
                round(res["macro"], 6),
                [round(res[v]["f1"], 5) for v in CATEGORIES],
                info["fixed"],
                info["broken"],
            )
        else:
            print(mode, "test changes", len(changes))
        report[mode] = info
    (out / f"{split}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    from catboost import CatBoostRanker
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=ROOT / "artifacts/foundation")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    p = args.project
    run = p / (p / "latest.txt").read_text().strip()
    data = ROOT / "data/raw"
    out = ROOT / "artifacts/rank_local" / run.name
    out.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "artifacts/intent" / run.name / "val_intent.csv").exists():
        parser.error("First run cascade/intent.py for this project")
    val, test = [read(data, k) for k in ("val", "test")]
    h = hashlib.sha256()
    for f in [data / f"{k}.csv" for k in ("train", "val", "test")] + [
        ROOT / "experiments/automatic" / f for f in ("candidates.py", "solution.py")
    ]:
        h.update(f.read_bytes())
    stamp = out / "fingerprint"
    saved = stamp.exists() and stamp.read_text() == h.hexdigest()
    if args.fit or not saved or not (out / "pair.cbm").exists():
        blocked = {c.group for c in val + test}
        train = [c for c in read(data, "train") if c.group not in blocked]
        model = train_model(train, out)
    else:
        model = CatBoostRanker().load_model(str(out / "pair.cbm"))
    for split, chats in [("val", val), ("test", test)]:
        scores = predict(model, chats)
        evaluate(run, out, split, chats, scores)
        (out / f"{split}_rank.json").write_text(
            json.dumps({c.id: r for c, r in zip(chats, scores, strict=True)}, ensure_ascii=False)
        )

    stamp.write_text(h.hexdigest())
    (out / "answer.csv").write_bytes((out / "test_selected.csv").read_bytes())
    print(out / "answer.csv")


if __name__ == "__main__":
    main()
