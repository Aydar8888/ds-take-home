import csv
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .paths import DATA, OUT, WORK


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf8") as stream:
        return {r["chat_id"]: r for r in csv.DictReader(stream)}


def norm(t: str) -> str:
    return re.sub(r"\d+(?:[., ]\d+)*", "0", " ".join(t.lower().split()))


def docs(ms: list[dict]) -> list[str]:
    b = [norm(m["text"]) for m in ms if not m["side"]]
    return [
        " | ".join(b),
        " | ".join(("S " if m["side"] else "B ") + norm(m["text"]) for m in ms),
        " | ".join(t for t in b if "0" in t),
    ]


def build() -> None:
    """Найти 20 соседей и передать первые пять в итоговую проверку."""
    d = [read(DATA / (s + ".csv")) for s in ("train", "val", "test")]
    out = OUT / "v11"
    out.mkdir(parents=True, exist_ok=True)
    result_by_id = {}
    for cat in ["Services", "Realty", "Goods", "Transport"]:
        rows = [[r for r in ds.values() if r["vertical"] == cat] for ds in d]
        train = rows[0]
        queries = rows[1] + rows[2]
        texts = [docs(json.loads(r["payload"])) for r in train + queries]
        result = {}
        for j in range(4):
            col = [x[j % 3] for x in texts]
            vec = TfidfVectorizer(
                analyzer="word" if j == 3 else "char",
                ngram_range=(1, 2) if j == 3 else (2, 4),
                min_df=2,
                sublinear_tf=True,
                dtype=np.float32,
                token_pattern=r"\w+",
            )
            a = vec.fit_transform(col[: len(train)])
            b = vec.transform(col[len(train) :])
            idx = []
            sim = []
            for k in range(0, b.shape[0], 128):
                mat = (b[k : k + 128] @ a.T).toarray()
                top = np.argpartition(-mat, 20, axis=1)[:, :20]
                top = np.take_along_axis(
                    top, np.argsort(-np.take_along_axis(mat, top, axis=1)), axis=1
                )
                idx.extend(top)
                sim.extend(np.take_along_axis(mat, top, axis=1))
            result[str(j)] = np.array(idx)
            result["s" + str(j)] = np.array(sim)
        np.savez_compressed(
            out / (cat + ".npz"),
            **result,
            ids=[r["chat_id"] for r in queries],
            train=[r["chat_id"] for r in train],
        )
        print(cat, flush=True)

        train_ids = np.array([r["chat_id"] for r in train])
        for i, row in enumerate(queries):
            ids = [train_ids[result[str(j)][i, :5]].tolist() for j in range(4)]
            similarity = np.mean([result["s" + str(j)][i, 0] for j in range(4)])
            result_by_id[row["chat_id"]] = dict(ids=ids, similarity=float(similarity))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "neighbors.json").write_text(json.dumps(result_by_id), encoding="utf8")


if __name__ == "__main__":
    build()
