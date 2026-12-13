import csv
import json
import numpy as np


def read(file, field):
    with open(file, encoding="utf8", newline="") as f:
        return {r["chat_id"]: r[field] for r in csv.DictReader(f)}


def score(rows, pred, gold):
    result = {}
    for cat in ("Goods", "Realty", "Transport", "Services"):
        ids = [r["id"] for r in rows if r["category"] == cat]
        c = sum(pred[i] == gold[i] != "NONE" for i in ids)
        result[cat] = (
            2 * c / sum(int(pred[i] != "NONE") + int(gold[i] != "NONE") for i in ids)
        )
    result["macro"] = sum(result.values()) / 4
    return result


def compare(data, out, signature):
    files = sorted(out.glob("epoch_*.npz"))
    report = {}
    for split, ds, basefile in [
        ("val", data[1], "base.csv"),
        ("test", data[2], "answer.csv"),
    ]:
        rows, _, _, bounds = ds
        base = read(basefile, "target_price")
        assert set(base) == {r["id"] for r in rows}
        if split == "val":
            gold = read("val.csv", "target")
        values = []
        for file in files:
            with np.load(file) as f:
                assert str(f["signature"]) == signature
                values.append(f[split])
        logits = np.mean(values[-2:], axis=0)
        preds = {"V6": base, "listwise": {}, "rescue": {}, "consensus": {}}
        for row, a, b in zip(rows, bounds[:-1], bounds[1:], strict=True):
            key = row["id"]
            old = base[key]
            options = {"NONE": 0.0}
            for j, (m, l, h) in enumerate(row["spans"], a):
                text = row["messages"][m]["text"][l:h]
                options[text] = max(float(logits[j]), options.get(text, -100.0))
            top = max(options, key=options.get)
            gap = options[top] - max(
                (v for t, v in options.items() if t != top), default=0.0
            )
            preds["listwise"][key] = top
            preds["rescue"][key] = top if old == "NONE" and gap >= 3 else old
            preds["consensus"][key] = (
                top
                if gap >= 4
                and (old == "NONE" or top != "NONE" or options.get(old, 0) < -5)
                else old
            )
        for name, p in preds.items():
            changed = [i for i in p if p[i] != base[i]]
            stats = {"changes": len(changed)}
            if split == "val":
                stats.update(score(rows, p, gold))
                stats.update(
                    fixed=sum(p[i] == gold[i] for i in changed),
                    broken=sum(base[i] == gold[i] for i in changed),
                )
            report[split + "_" + name] = stats
            print(split, name, stats)
            if name != "V6":
                with (out / f"{split}_{name}.csv").open(
                    "w", encoding="utf8", newline=""
                ) as f:
                    w = csv.writer(f)
                    w.writerow(["chat_id", "target_price"])
                    w.writerows(p.items())
    (out / f"report_{len(files)}.json").write_text(json.dumps(report, indent=2))
