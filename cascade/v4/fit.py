"""Групповая валидация и повторное обучение на train и val для теста."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cascade/v3"))
from common import load  # noqa: E402

OUT = ROOT / "artifacts/v4"


def mask(x):
    return re.sub(r"\d+", "0", x.lower())


def collect():
    sets, sig = load(ROOT / "artifacts/v3/input")
    rows = [r for ds in sets for r in ds[0]]
    x = np.vstack([ds[1] for ds in sets])
    y = np.concatenate([ds[2] for ds in sets])
    owners = np.repeat(np.arange(len(rows)), [len(r["spans"]) for r in rows])
    groups = {}
    group = np.array(
        [
            groups.setdefault(
                tuple((m["side"], " ".join(m["text"].lower().split())) for m in r["messages"]),
                len(groups),
            )
            for r in rows
        ]
    )
    strata = np.array([r["category"] + str(r["offer"]) for r in rows])
    split = np.cumsum([len(ds[0]) for ds in sets])
    cat = np.array([r["category"] for r in rows])
    docs = []
    msg = []
    features = []
    for i, r in enumerate(rows):
        ms = r["messages"]
        for j, a, b in r["spans"]:
            t = ms[j]["text"]
            prev = ms[j - 1]["text"] if j else ""
            after = ms[j + 1]["text"] if j + 1 < len(ms) else ""
            val = t[a:b]
            docs.append(
                mask(prev[-48:])
                + " <"
                + cat[i]
                + "> "
                + mask(t[max(0, a - 55) : a])
                + " [ "
                + mask(val)
                + " ] "
                + mask(t[b : b + 55])
                + " <ответ> "
                + mask(after[:42])
            )
            msg.append((i, j))
            features.append(
                [
                    a == 0,
                    b == len(t),
                    len(t) - b,
                    a,
                    cat[i] == "Services",
                    "?" in t[b : b + 4],
                    len(re.findall(r"\d+", val)),
                    bool(re.search(r"руб|₽|тыс|млн", val, re.I)),
                ]
            )
    x = np.column_stack((x, np.float32(features)))
    return SimpleNamespace(
        rows=rows,
        x=x,
        y=y,
        owners=owners,
        group=group,
        strata=strata,
        split=split,
        cat=cat,
        docs=docs,
        msg=msg,
        sig=sig,
    )


def nearest(d, fit, query, vec, idx):

    seen = {}
    for j in fit:
        key = d.msg[j]
        if key not in seen or d.y[j]:
            seen[key] = j
    pool = np.array(list(seen.values()))
    result = np.zeros((len(query), 6), np.float32)
    category = d.cat[d.owners]
    for c in np.unique(category):
        candidates = pool[category[pool] == c]
        search = np.where(category[query] == c)[0]
        keys = vec[idx[candidates]]
        for pos in range(0, len(search), 256):
            ids = search[pos : pos + 256]
            scores = vec[idx[query[ids]]] @ keys.T
            k = min(20, len(candidates))
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            top = np.take_along_axis(
                top, np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1), axis=1
            )
            sim = np.take_along_axis(scores, top, axis=1)
            chosen = candidates[top]
            hit = d.y[chosen]
            weight = np.exp(18 * (sim - sim[:, :1]))
            same = d.x[chosen, 23] == d.x[query[ids], 23, None]
            result[ids] = np.column_stack(
                [
                    sim[:, 0],
                    hit[:, :5].mean(1),
                    hit.mean(1),
                    (hit * weight).sum(1) / weight.sum(1),
                    (same * hit).mean(1),
                    sim.mean(1),
                ]
            )
    return result


def run(d, final):
    cut = d.split[int(final)]
    stop = d.split[int(final) + 1]
    rows = np.arange(cut)

    rows = rows[~np.isin(d.group[rows], d.group[cut:stop])]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=2026)
    name = "final" if final else "dev"
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    vector = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        max_features=45000,
        min_df=4,
        sublinear_tf=True,
        dtype=np.float32,
    )
    print(name, "dialogs", len(rows), flush=True)
    ext = np.where((d.owners >= cut) & (d.owners < stop))[0]
    for fold, (a, b) in enumerate(folds.split(rows, d.strata[rows], d.group[rows])):
        file = folder / f"fold{fold}.npz"
        if file.exists():
            with np.load(file) as f:
                if str(f["sig"]) == d.sig:
                    continue
        tr = np.where(np.isin(d.owners, rows[a]))[0]
        hold = np.where(np.isin(d.owners, rows[b]))[0]
        query = np.r_[hold, ext]
        print(name, fold + 1, "trees", len(tr), flush=True)
        model = CatBoostClassifier(
            iterations=520,
            depth=6,
            learning_rate=0.075,
            l2_leaf_reg=6,
            random_seed=723 + fold,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(d.x[tr], d.y[tr])
        tree = model.predict(d.x[query], prediction_type="RawFormulaVal", thread_count=4)
        print(name, fold + 1, "text", flush=True)
        u = vector.fit_transform(d.docs[i] for i in tr)
        svm = LinearSVC(C=0.65, dual=True, max_iter=700, random_state=723).fit(u, d.y[tr])
        del u
        text = svm.decision_function(vector.transform(d.docs[i] for i in query))
        with file.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(
                f, hold=hold, ext=ext, scores=np.column_stack((tree, text)), sig=d.sig
            )
        file.with_suffix(".tmp").replace(file)
    print(name, "complete", flush=True)


def knn(d, final):
    folder = OUT / ("final" if final else "dev")
    with np.load(OUT / "e5.npz") as emb:
        if str(emb["sig"]) != d.sig:
            raise ValueError("E5 input mismatch")
        vec, idx = emb["vec"], emb["idx"]
    parts = []
    for fold in range(5):
        with np.load(folder / f"fold{fold}.npz") as f:
            parts.append((f["hold"], f["ext"]))
    for fold, (hold, ext) in enumerate(parts):
        path = folder / f"knn{fold}.npz"
        if path.exists():
            with np.load(path) as f:
                if str(f["sig"]) == d.sig and np.array_equal(hold, f["hold"]):
                    continue
        tr = np.concatenate([a for i, (a, _) in enumerate(parts) if i != fold])
        print(folder.name, "KNN", fold + 1, flush=True)
        kn = nearest(d, tr, np.r_[hold, ext], vec, idx)
        np.savez_compressed(path, scores=kn, sig=d.sig, hold=hold)


if __name__ == "__main__":
    data = collect()
    run(data, False)
    run(data, True)
    knn(data, False)
    knn(data, True)
