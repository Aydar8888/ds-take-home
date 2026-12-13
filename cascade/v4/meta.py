"""Настройка стекинга по отложенным оценкам и проверка на val."""

import json

import numpy as np
import optuna
from fit import OUT, ROOT, collect
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from combine import CATEGORIES, NONE, metrics, read, write  # isort: skip

optuna.logging.set_verbosity(optuna.logging.WARNING)


def features(d, folder):
    oof = np.full((len(d.y), 8), np.nan)
    external = []
    for i in range(5):
        with np.load(folder / f"fold{i}.npz") as f, np.load(folder / f"knn{i}.npz") as k:
            hold = f["hold"]
            ext = f["ext"]
            if (
                str(f["sig"]) != d.sig
                or str(k["sig"]) != d.sig
                or not np.array_equal(hold, k["hold"])
            ):
                raise ValueError("Cache mismatch")
            if np.isfinite(oof[hold]).any():
                raise ValueError("Repeated fold")
            z = np.column_stack([f["scores"], k["scores"]])
            oof[hold] = z[: len(hold)]
            external.append(z[len(hold) :])
    train = np.flatnonzero(np.isfinite(oof[:, 0]))
    oof[ext] = np.mean(external, axis=0)
    return train, ext, oof


def build(d, idx, values):

    rows = []
    owners = []
    texts = []
    targets = []
    offset = np.r_[0, np.cumsum([len(r["spans"]) for r in d.rows])]
    for i in np.unique(d.owners[idx]):
        r = d.rows[i]
        by_text = {}
        for j, (m, a, b) in enumerate(r["spans"]):
            text = r["messages"][m]["text"][a:b]
            by_text.setdefault(text, []).append(offset[i] + j)
        ids = [max(ids, key=lambda k: values[k, 0]) for ids in by_text.values()]
        z = values[ids]
        for k, (t, j) in enumerate(zip(by_text, ids, strict=True)):
            diff = (
                (z[k, :2] - np.delete(z[:, :2], k, axis=0).max(axis=0))
                if len(ids) > 1
                else [4.0, 1.0]
            )
            rows.append(
                [
                    *z[k, :2],
                    *np.clip(diff, -5, 5),
                    np.log1p(len(ids)),
                    np.log1p(len(t)),
                    *[float(d.cat[i] == v) for v in CATEGORIES],
                    *z[k, 2:],
                ]
            )
            owners.append(i)
            texts.append(t)
            targets.append(d.y[j])
    return np.array(rows), np.array(owners), np.array(texts), np.array(targets)


def stack(source, target, group):
    x, i, _, y = source
    z = target[0]
    oof = np.zeros((len(x), 3))
    output = np.zeros((len(z), 3))
    for k, end in enumerate((10, 16, 16)):

        def fit(mask, end=end, k=k):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=(0.15 if k < 2 else 0.01), solver="liblinear", random_state=723
                ),
            )
            return clf.fit(x[mask, :end], y[mask])

        for f in range(5):
            mask = group[i] % 5 == f
            oof[mask, k] = fit(~mask).decision_function(x[mask, :end])
        output[:, k] = fit(np.ones(len(y), bool)).decision_function(z[:, :end])
    return oof, output


def tune(d, source, train_idx, oof):
    owners = source[1]
    y = source[-1]
    starts = np.flatnonzero(np.r_[True, np.diff(owners) != 0])
    cat = np.array([CATEGORIES.index(c) for c in d.cat[owners[starts]]])
    actual = np.array(
        [sum(d.rows[i]["offer"] for i in train_idx if d.cat[i] == v) for v in CATEGORIES]
    )

    def objective(trial):
        kn = trial.suggest_float("knn", 0, 1)
        shrink = trial.suggest_float("shrink", 0, 1)
        score = (1 - kn) * oof[:, 0] + kn * ((1 - shrink) * oof[:, 1] + shrink * oof[:, 2])
        cut = np.array([trial.suggest_float(c, -0.95, 0.25) for c in CATEGORIES])
        emitted = np.maximum.reduceat(score, starts) >= cut[cat]
        correct = np.maximum.reduceat(
            np.where(y > 0, score, -np.inf), starts
        ) == np.maximum.reduceat(score, starts)
        hits = np.bincount(cat[emitted & correct], minlength=4)
        return np.mean(
            2 * hits / (actual + np.bincount(cat[emitted], minlength=4))
        ) - 0.002 * np.mean((cut + 0.4) ** 2)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=723))
    study.optimize(objective, n_trials=80)
    return study.best_params


def run(d, final, settings):
    folder = OUT / ("final" if final else "dev")
    train, ext, values = features(d, folder)
    source = build(d, train, values)
    target = build(d, ext, values)
    oof, output = stack(source, target, d.group)
    if not final:
        settings = tune(d, source, np.arange(d.split[0]), oof)
        (OUT / "params.json").write_text(json.dumps(settings, indent=2))
    w = settings["knn"]
    u = settings["shrink"]
    avg = (1 - w) * output[:, 0] + w * ((1 - u) * output[:, 1] + u * output[:, 2])
    split = "test" if final else "val"
    chats = read(ROOT / "data/raw", split)
    begin = d.split[int(final)]
    for i, c in enumerate(chats):
        if c.id != d.rows[begin + i]["id"]:
            raise ValueError("IDs changed")
    for name, logits in (("trees_text", output[:, 0]), ("semantic", output[:, 1]), ("tuned", avg)):
        best = [(NONE, -1e6) for c in chats]
        for i, t, x in zip(target[1] - begin, target[2], logits, strict=True):
            if x > best[i][1]:
                best[i] = (str(t), float(x))
        pred = [
            t if x >= (settings[c.category] if name == "tuned" else -0.4) else NONE
            for c, (t, x) in zip(chats, best, strict=True)
        ]
        write(folder / f"{name}.csv", chats, pred)
        if not final:
            m = metrics(chats, pred)
            print(
                name, round(m["macro"], 6), [round(m[v]["f1"], 5) for v in CATEGORIES], flush=True
            )
    np.savez_compressed(
        folder / "stack.npz",
        owner=target[1] - begin,
        texts=target[2],
        features=target[0],
        logits=output,
        weighted=avg,
    )
    return settings


if __name__ == "__main__":
    d = collect()
    params = run(d, False, None)
    print(params, flush=True)
    run(d, True, params)
