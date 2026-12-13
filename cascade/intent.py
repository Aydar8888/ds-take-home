"""Классификатор намерения покупателя для категории Services."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from data import NONE, ROOT, metrics, money_features, read, write
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

SERVICE = "Services"


def examples(chats, train=False):
    rows, labels, texts, keys, groups = [], [], [], [], []
    for c in chats:
        if c.category != SERVICE:
            continue
        spans, features, context = money_features(c.messages)
        if train and c.target != NONE and not any(s.text == c.target for s in spans):
            continue
        for s, x, fields in zip(spans, features, context, strict=True):
            left, shape, right, _, _, before, after = fields
            text = f"{before[-65:]} покупатель {left[-70:]} PRICE {right[:65]} ответ {after[:45]}"
            texts.append(text)
            rows.append(x)
            keys.append((c.id, s.text))
            groups.append(c.group)
            labels.append(s.text == c.target)
    return np.asarray(rows, dtype=np.float32), texts, np.asarray(labels, dtype=int), keys, groups


def lexical(train, test, y):
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=3, max_features=60000, sublinear_tf=True
    )
    x = vectorizer.fit_transform(train)
    clf = LogisticRegression(C=8, solver="liblinear", random_state=723)
    clf.fit(x, y)
    return clf.decision_function(vectorizer.transform(test))


def fit(train, external):
    from catboost import CatBoostClassifier
    x, text, y, _, groups = examples(train, True)
    z, other, _, keys, _ = examples(external)
    ids = {}
    indices = [ids.setdefault(g, len(ids)) for g in groups]
    print("Train candidate rows", len(y), "positive", sum(y), flush=True)
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(4, shuffle=True, random_state=723)
    for a, b in cv.split(x, y, indices):
        oof[b] = lexical([text[i] for i in a], [text[i] for i in b], y[a])
    extra = lexical(text, other, y)
    x = np.column_stack([x, oof])
    z = np.column_stack([z, extra])
    probs = []
    for depth in (5, 7):
        model = CatBoostClassifier(
            depth=depth,
            iterations=450,
            learning_rate=0.065,
            random_seed=723 + depth,
            l2_leaf_reg=5,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x, y)
        probs.append(model.predict_proba(z)[:, 1])
    result = {}
    for (cid, key), p in zip(keys, np.mean(probs, axis=0), strict=True):
        d = result.setdefault(cid, {})
        d[key] = max(d.get(key, 0), float(p))
    return result


def refine(chat, record, scores, mode):
    opts = record["options"]
    base = list(opts)[record["winner"]]
    if chat.category != SERVICE or len(opts) < 2 or mode == "base":
        return base
    k = max(range(1, len(opts)), key=record["p"].__getitem__)
    top = list(opts)[k]
    if record["p"][k] <= 0:
        return base
    margin = (1 - record["risk"]) * (1 if record["winner"] else -1)
    local = scores.get(top, 0)
    if mode == "blend":
        return top if (margin + local - 0.35) >= 0 else NONE
    if margin <= -0.05:
        return NONE
    if mode == "threshold":
        return top

    if mode != "rules" and local < 0.1 and max(scores.values(), default=0) - local > 0.15:
        return NONE
    if mode == "veto":
        return top

    expanded = set()
    rejected = 0
    for i, start, end in opts[top]:
        text = chat.messages[i]["text"]
        left = text[max(0, start - 50) : start].lower()
        right = text[end : end + 50].lower()
        if re.search(r"\b(?:дорого|не потяну|не устраивает)\W*$", left) or re.match(
            r"\W*(?:(?:это )?за (?:что|какую|какой)|(?:наш[её]л[аи]?|купил[аи]?) (?:уже|у других)|слишком дорого)\b",
            right,
        ):
            rejected += 1
            continue
        prefix = re.search(r"\b(?:тысяч[аиу]?|тыс\.?|миллион(?:а|ов)?)\s+$", left)
        if prefix and re.fullmatch(r"\d+(?:[.,]\d+)?", top):
            expanded.add(text[start - len(prefix.group()) : end])
    if rejected == len(opts[top]):
        return NONE
    if len(expanded) == 1:
        return expanded.pop()
    return top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=ROOT / "artifacts/foundation")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    project = args.project
    run = project / (project / "latest.txt").read_text().strip()
    out = ROOT / "artifacts/intent" / run.name
    out.mkdir(exist_ok=True, parents=True)
    val, test = [read(ROOT / "data/raw", name) for name in ("val", "test")]
    blocked = {c.group for c in val + test}
    train = [
        c
        for c in read(ROOT / "data/raw", "train")
        if c.category == SERVICE and c.group not in blocked
    ]
    print("Services train", len(train), sum(c.target != NONE for c in train), flush=True)
    assert not {c.id for c in val}.intersection(c.id for c in test)
    fingerprint = hashlib.sha256()
    for f in [
        Path(__file__),
        ROOT / "experiments/automatic/candidates.py",
        ROOT / "cascade/data.py",
        *(ROOT / "data/raw" / f"{n}.csv" for n in ("train", "val", "test")),
    ]:
        fingerprint.update(f.read_bytes())
    cache = out / "fingerprint"
    if (
        not args.retrain
        and cache.exists()
        and cache.read_text() == fingerprint.hexdigest()
        and (out / "scores.json").exists()
    ):
        scores = json.loads((out / "scores.json").read_text())
    else:
        scores = fit(train, val + test)
        (out / "scores.json").write_text(json.dumps(scores, ensure_ascii=False))

        cache.write_text(fingerprint.hexdigest())
    for split, chats in [("val", val), ("test", test)]:
        records = json.loads((run / f"{split}.json").read_text())
        if [(r["id"], r["category"]) for r in records] != [(c.id, c.category) for c in chats]:
            raise ValueError("Check input split and run directory")
        for mode in ("base", "threshold", "blend", "veto", "rules", "intent"):
            preds = [
                refine(c, r, scores.get(c.id, {}), mode)
                for c, r in zip(chats, records, strict=True)
            ]
            if mode == "base":
                base = preds
            if split == "val":
                result = metrics(chats, preds)
                fixed = sum(a != c.target == b for a, b, c in zip(base, preds, chats, strict=True))
                broken = sum(a == c.target != b for a, b, c in zip(base, preds, chats, strict=True))
                print(
                    mode,
                    round(result["macro"], 5),
                    round(result["Services"]["f1"], 5),
                    fixed,
                    broken,
                )
            else:
                print(mode, "test changed", sum(a != b for a, b in zip(base, preds, strict=True)))
            write(out / f"{split}_{mode}.csv", chats, preds)
    (out / "answer.csv").write_bytes((out / "test_intent.csv").read_bytes())
    print(out / "answer.csv")


if __name__ == "__main__":
    main()
