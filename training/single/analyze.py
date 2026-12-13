import io
import zipfile
import json
import csv
from pathlib import Path
import numpy as np
from common import load
from compare import read, score

dest = Path("artifacts/training")
data, sig = load(Path("artifacts/v3/input"))
gold = read("data/raw/val.csv", "target")
archive = zipfile.ZipFile(dest / "V7_results.zip")
epochs = []
for k in range(1, 4):
    f = np.load(io.BytesIO(archive.read(f"epoch_{k}.npz")))
    assert str(f["signature"]) == sig and f["complete"]
    epochs.append(f)
report = {}
for split, ds, file in [("val", data[1], "base"), ("test", data[2], "answer")]:
    rows, _, _, bounds = ds
    base = read(f"artifacts/training/{file}.csv", "target_price")
    old = [
        read(f"artifacts/v3/repeat/{split}_{v}.csv", "target_price")
        for v in ["stack", "colab", "rubase"]
    ]
    z = np.stack([f[split] for f in epochs])
    assert z.shape == (3, bounds[-1]) and np.isfinite(z).all()
    pred = {}
    changes = []
    for r, a, b in zip(rows, bounds[:-1], bounds[1:], strict=True):
        i = r["id"]
        opts = {"NONE": np.zeros(3)}
        for j, (m, l, h) in enumerate(r["spans"], a):
            t = r["messages"][m]["text"][l:h]
            opts[t] = np.maximum(opts.get(t, -100), z[:, j])
        vals = np.stack(list(opts.values()))
        names = list(opts)
        choice = [names[j] for j in vals.argmax(0)]
        mean = names[vals.mean(1).argmax()]
        margins = np.sort(vals, axis=0)
        gap = min(margins[-1] - margins[-2]) if len(names) > 1 else 0
        unanimous = len(set(choice)) == 1
        votes = sum(d[i] == mean for d in old)
        for label, t in zip(["epoch1", "epoch2", "epoch3", "mean"], choice + [mean]):
            pred.setdefault(label, {})[i] = t
        for label, ok in [
            ("stable", unanimous),
            ("supported", unanimous and votes >= 2),
            ("strong", unanimous and gap >= 2),
            ("supported_strong", unanimous and votes >= 2 and gap >= 2),
        ]:
            pred.setdefault(label, {})[i] = mean if ok else base[i]
        if mean != base[i]:
            changes.append(
                [
                    i,
                    r["category"],
                    base[i],
                    mean,
                    *choice,
                    round(float(gap), 2),
                    votes,
                    gold[i] if split == "val" else "",
                ]
            )
    for label, p in pred.items():
        diff = [i for i in p if p[i] != base[i]]
        s = {"changes": len(diff)}
        if split == "val":
            s.update(score(rows, p, gold))
            s.update(
                fixed=sum(p[i] == gold[i] for i in diff),
                broken=sum(base[i] == gold[i] for i in diff),
            )
        report[split + "_" + label] = s
        print(
            split,
            label,
            len(diff),
            round(s.get("macro", 0), 5),
            s.get("fixed"),
            s.get("broken"),
        )
    import re

    rerank = base.copy()
    for row in rows:
        i = row["id"]
        t = pred["strong"][i]
        if t == base[i] or "NONE" in (base[i], t):
            continue
        if any(re.search(r"обмен|доплат", m["text"], re.I) for m in row["messages"]):
            continue
        rerank[i] = t

    with (dest / f"rerank_{split}.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["chat_id", "target_price"])
        w.writerows(rerank.items())
    report[split + "_rerank"] = {"changes": sum(base[i] != rerank[i] for i in base)}
    if split == "val":
        report["val_rerank"].update(score(rows, rerank, gold))
(dest / "single_metrics.json").write_text(json.dumps(report, indent=2))
