import json
import re
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from .paths import ROOT, WORK


def build() -> None:
    """Собрать индексы групп и прогнозы для обучения ранжировщика."""
    WORK.mkdir(parents=True, exist_ok=True)
    rows = json.loads((ROOT / "artifacts/v3/input/train.json").read_text())

    def norm(t):
        return re.sub(r"\d+", "0", " ".join(t.lower().split()))

    groups = [str([(m["side"], norm(m["text"])) for m in r["messages"]]) for r in rows]
    strata = [r["category"] + str(r["offer"]) for r in rows]
    folds = np.full(len(rows), -1, dtype=np.int8)
    for k, (a, b) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=723).split(
            rows, strata, groups
        )
    ):
        assert not set(np.array(groups, dtype=object)[a]) & set(
            np.array(groups, dtype=object)[b]
        )
        folds[b] = k
        print(
            k,
            len(b),
            sum(rows[i]["category"] == "Services" and rows[i]["offer"] for i in b),
        )
    assert min(folds) == 0
    f = np.load(ROOT / "artifacts/v5/oof.npz")
    assert (
        str(f["signature"])
        == (ROOT / "artifacts/v3/input/signature.txt").read_text().strip()
    )

    np.savez_compressed(
        WORK / "aux.npz",
        folds=folds,
        signature=f["signature"],
        **{k: f[k].astype("f2") for k in ["train", "val", "test"]},
    )
