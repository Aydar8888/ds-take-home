"""Фильтр неподтверждённых цен для категорий кроме Services."""

import json

import numpy as np
from referee import CATEGORIES, NONE, SCORES, load_csv, metrics, out, read, root, upper, write


def main():
    dest = out / "veto"
    dest.mkdir(exist_ok=True)
    report = {}
    with np.load(root / "artifacts/v3/presence.npz") as f:
        assert (
            str(f["signature"]) == (root / "artifacts/v3/input/signature.txt").read_text().strip()
        )
        for split in ("val", "test"):
            cs = read(root / "data/raw", split)
            assert [c.id for c in cs] == [
                r["id"] for r in json.loads((root / f"artifacts/v3/input/{split}.json").read_text())
            ]
            base = load_csv(out / f"{split}_add_0.2.csv", cs)
            qa = [json.loads((out / f"{split}_{k}.json").read_text()) for k in (1, 2)]
            a = base.copy()
            for i, (c, p) in enumerate(zip(cs, f[split], strict=True)):
                if (
                    c.category != "Services"
                    and p < 0.5
                    and all(max(q[c.id].values(), default=-20) < 0 for q in qa)
                ):
                    a[i] = NONE
            d = {}
            ceiling = 0.886465
            ref = (
                base
                if split == "val"
                else load_csv(root / "artifacts/v3/repeat/answer.csv", cs)
            )
            for cat in CATEGORIES:
                pairs = [
                    (x, y, c.target)
                    for x, y, c in zip(ref, a, cs, strict=True)
                    if c.category == cat
                ]
                if split == "val":
                    d[cat] = [
                        sum(x != g == y for x, y, g in pairs),
                        sum(x == g != y for x, y, g in pairs),
                    ]
                else:
                    changes = [
                        sum(x == NONE != y for x, y, _ in pairs),
                        sum(x != NONE == y for x, y, _ in pairs),
                        sum(x != y and NONE not in (x, y) for x, y, _ in pairs),
                    ]
                    d[cat] = changes
                    ceiling += (
                        upper(
                            len(pairs), sum(x != NONE for x, y, _ in pairs), *changes, SCORES[cat]
                        )
                        / 4
                    )
            print(split, d)
            if split == "val":
                report.update(base=metrics(cs, base), veto=metrics(cs, a), fixed_broken=d)
                print(report["veto"]["macro"])
            else:
                report.update(stepik_changes=d, ceiling=ceiling)
                print(
                    "ceiling", ceiling, "removed", sum(x != y for x, y in zip(base, a, strict=True))
                )
            write(dest / f"{split}.csv", cs, a)
    (dest / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
