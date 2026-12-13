"""Предсказание цены покупателя и оценка точных совпадений."""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from candidates import TERMS, money_features, word_context
from calibration import apply_service_calibration, confidence_features, expected_cutoffs, fit_confidence

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
SEED = 723
ANSWER_HEADER = ("chat_id", "target_price")


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: list
    target: str = NONE


@dataclass
class Dataset:
    chats: list
    spans: list
    offsets: np.ndarray
    numeric: np.ndarray
    categories: list
    text: list
    labels: np.ndarray
    groups: np.ndarray


def read_chats(path, *, labeled, training=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"chat_id", "vertical", "payload"}
        if labeled:
            required.add("target")
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected columns {sorted(required)}")
        rows = [
            Chat(row["chat_id"], row["vertical"], json.loads(row["payload"]),
                 row["target"] if labeled else NONE)
            for row in reader
        ]
    ids = {row.chat_id for row in rows}
    if "" in ids or (not training and len(ids) != len(rows)):
        raise ValueError(f"{path}: empty or duplicate chat_id")
    if any(row.vertical not in VERTICALS for row in rows):
        raise ValueError(f"{path}: unknown vertical")
    if any(not row.target for row in rows):
        raise ValueError(f"{path}: empty target")
    if not training:
        return rows
    by_id = defaultdict(list)
    for row in rows:
        by_id[row.chat_id].append(row)

    return [copies[0] for copies in by_id.values() if all(row == copies[0] for row in copies)]


def load_datasets(data_dir):
    train = read_chats(data_dir / "train.csv", labeled=True, training=True)
    val = read_chats(data_dir / "val.csv", labeled=True)
    test = read_chats(data_dir / "test.csv", labeled=False)
    val_payloads = {json.dumps(chat.messages, sort_keys=True) for chat in val}
    train = [chat for chat in train if json.dumps(chat.messages, sort_keys=True) not in val_payloads]
    return [prepare(chats) for chats in (train, val, test)]


def prepare(chats):
    all_spans, all_nums, all_text = [], [], []
    categories, labels, groups = [], [], []
    offsets = [0]
    for group, chat in enumerate(chats):
        spans, num, text = money_features(chat.messages)
        all_spans.extend(spans)
        all_nums.extend(num)
        all_text.extend(text)
        group_size = len(spans)
        offsets.append(offsets[-1] + group_size)
        labels.extend(span.text == chat.target for span in spans)
        groups.extend([group] * group_size)
        for left, shape, right, prev, after, seller_prev, seller_after in text:
            before_word = word_context(left)
            after_word = word_context(right)
            categories.append([
                chat.vertical, shape, before_word[-1] if before_word else "",
                " ".join(before_word[-2:]), after_word[0] if after_word else "",
                " ".join(after_word[:2]), left[-5:], right[:5],
                left[-2:] + "|" + right[:2], "".join(word_context(prev)[-3:]),
                "".join(word_context(after)[:3]),
            ])
    return Dataset(chats, all_spans, np.asarray(offsets), np.asarray(all_nums, dtype=np.float32),
                   categories, all_text, np.asarray(labels, dtype=np.int8), np.asarray(groups, dtype=np.int32))


def lexical_features(features, vertical):
    left, shape, right, prev, after, seller_prev, seller_after = features
    left_words = word_context(left)
    right_words = word_context(right)
    tokens = [
        f"v:{vertical}", f"shape:{shape}", f"shape-v:{vertical}:{shape}",
        f"start:{not left.strip()}", f"end:{not right.strip()}",
    ]
    for size in (1, 2, 3):
        prefix = " ".join(left_words[-size:])
        suffix = " ".join(right_words[:size])
        tokens.extend((f"L{size}:{prefix}", f"R{size}:{suffix}",
                       f"B{size}:{prefix}|{suffix}", f"S{size}:{prefix}|{shape}|{suffix}"))
    for source, value in (("l", left[-60:]), ("r", right[:60]), ("p", prev[-100:]),
                          ("a", after[:100]), ("sp", seller_prev[-100:]), ("sa", seller_after[:100])):
        words = word_context(value)
        tokens.extend(f"{source}w:{word}" for word in words)
        tokens.extend(f"{source}b:{a} {b}" for a, b in zip(words, words[1:]))
    for source, value in (("l", left[-22:] + "|"), ("r", "|" + right[:22]), ("s", "|" + shape + "|")):
        for size in (2, 3, 4):
            tokens.extend(f"{source}c:{value[i:i+size]}" for i in range(len(value) - size + 1))
    return dict.fromkeys(tokens, 1.0)


def sparse_matrix(dataset):
    hasher = FeatureHasher(n_features=2**20, input_type="dict", dtype=np.float64)
    return hasher.transform(
        lexical_features(features, dataset.chats[group].vertical)
        for features, group in zip(dataset.text, dataset.groups)
    )


def sparse_scores(train, datasets):
    train_matrix = sparse_matrix(train)
    matrices = [sparse_matrix(dataset) for dataset in datasets]
    strata = [f"{chat.vertical}/{chat.target == NONE}" for chat in train.chats]
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    oof = np.zeros(len(train.spans))
    external = [np.zeros(len(dataset.spans)) for dataset in datasets]
    with threadpool_limits(limits=2):
        for fit, hold in folds.split(strata, strata):
            fit_mask = np.isin(train.groups, fit)
            hold_mask = np.isin(train.groups, hold)
            model = LogisticRegression(C=0.6, solver="liblinear", max_iter=160)
            model.fit(train_matrix[fit_mask], train.labels[fit_mask])
            oof[hold_mask] = model.decision_function(train_matrix[hold_mask])
            for output, matrix in zip(external, matrices):
                if matrix.shape[0]:
                    output += model.decision_function(matrix) / folds.n_splits
    return oof, external


def tree_pool(dataset, lexical):

    competing = np.empty(len(lexical), dtype=np.float32)
    margin = np.empty(len(lexical), dtype=np.float32)
    for begin, end in zip(dataset.offsets, dataset.offsets[1:]):
        if end == begin:
            continue
        scores = lexical[begin:end]
        best = int(scores.argmax())
        competing[begin:end] = scores[best]
        if len(scores) > 1:
            competing[begin + best] = np.partition(scores, -2)[-2]
        else:
            competing[begin + best] = -12
        margin[begin:end] = scores - competing[begin:end]

    numeric = np.column_stack((dataset.numeric, lexical, competing, margin))
    frame = np.empty((len(lexical), numeric.shape[1] + len(dataset.categories[0])), dtype=object)
    frame[:, :numeric.shape[1]] = numeric
    frame[:, numeric.shape[1]:] = dataset.categories
    return Pool(frame, dataset.labels, cat_features=list(range(numeric.shape[1], frame.shape[1])))


def fit_trees(train, datasets, threads):
    train_lexical, external = sparse_scores(train, datasets)
    train_pool = tree_pool(train, train_lexical)
    external_pools = [tree_pool(data, scores) if len(scores) else None
                      for data, scores in zip(datasets, external)]
    configs = [
        (6, 750, 0.06, 6, 0.25),
        (8, 750, 0.06, 6, 0.25),
        (7, 900, 0.055, 8, 0.50),
    ]
    scores = [np.zeros(len(dataset.spans)) for dataset in datasets]
    for index, (depth, iterations, rate, regularization, fraction) in enumerate(configs):
        if index == 2:
            vertical_weight = {"Goods": 1.0, "Transport": 1.0, "Realty": 1.5, "Services": 3.5}
            weight = np.asarray([vertical_weight[chat.vertical] for chat in train.chats])
            train_pool.set_weight(weight[train.groups])
        model = CatBoostClassifier(
            depth=depth, iterations=iterations, learning_rate=rate,
            l2_leaf_reg=regularization, random_seed=SEED + index, thread_count=threads,
            loss_function="Logloss", verbose=False, allow_writing_files=False,
        )
        model.fit(train_pool)
        for output, pool in zip(scores, external_pools):
            if pool is not None:
                output += fraction * model.predict(pool, prediction_type="RawFormulaVal")
    return scores


def rank(dataset, scores):
    results = []
    for begin, end in zip(dataset.offsets, dataset.offsets[1:]):
        if begin == end:
            results.append((NONE, -np.inf))
            continue
        index = begin + int(np.argmax(scores[begin:end]))
        results.append((dataset.spans[index].text, float(scores[index])))
    return results


def f1(chats, predictions):
    counts = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for chat, prediction in zip(chats, predictions, strict=True):
        count = counts[chat.vertical]
        count[0] += prediction != NONE
        count[1] += chat.target != NONE
        count[2] += prediction != NONE and prediction == chat.target
    return {vertical: 2 * c / (p + t) if p + t else 0.0
            for vertical, (p, t, c) in counts.items()}


def select_thresholds(chats, ranked, indices):
    limits = {}
    for vertical in VERTICALS:
        rows = [i for i in indices if chats[i].vertical == vertical]
        true_count = sum(chats[i].target != NONE for i in rows)
        options = sorted(
            ((ranked[i][1], ranked[i][0] == chats[i].target) for i in rows if ranked[i][0] != NONE),
            reverse=True,
        )
        predicted = correct = 0
        best_f1, limit = 0.0, np.inf
        for position, (score, matched) in enumerate(options):
            predicted += 1
            correct += matched
            if position + 1 < len(options) and options[position + 1][0] == score:
                continue
            result = 2 * correct / (true_count + predicted)
            if result > best_f1:
                best_f1, limit = result, score
        limits[vertical] = limit
    return limits


def classify(chats, ranked, thresholds):
    return [span if score >= thresholds[chat.vertical] else NONE
            for chat, (span, score) in zip(chats, ranked, strict=True)]


def baseline(dataset):
    results = []
    for chat, begin, end in zip(dataset.chats, dataset.offsets, dataset.offsets[1:]):
        has_offer = []
        for message in chat.messages:
            text = message["text"] or ""
            has_offer.append(any(TERMS[key].search(text) for key in ("offer", "budget")))
        eligible = [
            dataset.spans[i] for i in range(begin, end)
            if has_offer[dataset.spans[i].message] and dataset.spans[i].amount > 0
        ]
        best = max(eligible, key=lambda span: (span.amount, len(span.text)), default=None)
        results.append(best.text if best else NONE)
    return results


def print_scores(label, scores):
    print(f"{label} macro-F1={np.mean(list(scores.values())):.5f}  "
          + "  ".join(f"{key}={value:.5f}" for key, value in scores.items()), flush=True)


def subset(values, indices):
    return [values[index] for index in indices]


def write_answer(path, dataset, predictions):
    rows = []
    for index, (chat, prediction) in enumerate(zip(dataset.chats, predictions, strict=True)):
        begin, end = dataset.offsets[index:index + 2]
        if prediction != NONE and not any(span.text == prediction for span in dataset.spans[begin:end]):
            raise ValueError(f"{chat.chat_id}: prediction is not an exact buyer span")
        rows.append((chat.chat_id, prediction))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
            temp = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\r\n")
            writer.writerow(ANSWER_HEADER)
            writer.writerows(rows)
        with temp.open(encoding="utf-8", newline="") as check:
            reader = csv.reader(check)
            if tuple(next(reader)) != ANSWER_HEADER or list(map(tuple, reader)) != rows:
                raise ValueError(f"{path}: generated CSV did not round-trip")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Wrote {len(rows)} rows to {path}", flush=True)


def validation_split(val):
    strata = [f"{chat.vertical}/{chat.target == NONE}" for chat in val.chats]
    return train_test_split(np.arange(len(val.chats)), train_size=0.45,
                            stratify=strata, random_state=SEED)


def report_validation(val, evaluation):
    eval_chats = subset(val.chats, evaluation)
    positives = sum(chat.target != NONE for chat in eval_chats)
    covered = sum(val.labels[val.offsets[i]:val.offsets[i + 1]].any() for i in evaluation)
    print(f"Validation evaluation: {len(evaluation)} dialogues, candidate recall {covered}/{positives}", flush=True)
    print_scores("Heuristic", f1(eval_chats, subset(baseline(val), evaluation)))


def service_calibrator(chats, entries, fit):
    estimate = fit_confidence(entries, chats, fit)
    cutoff = expected_cutoffs(chats, entries, estimate(entries), fit, ("Services",))["Services"]
    return estimate, cutoff


def report_calibration_cv(val, ranked, entries):
    strata = [f"{chat.vertical}/{chat.target == NONE}" for chat in val.chats]
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    pooled_chats, raw_predictions, service_predictions = [], [], []
    for fit, hold in folds.split(strata, strata):
        limits = select_thresholds(val.chats, ranked, fit)
        raw = classify(val.chats, ranked, limits)
        estimate, cutoff = service_calibrator(val.chats, entries, fit)
        revised = apply_service_calibration(val.chats, entries, estimate(entries), cutoff, raw)
        pooled_chats.extend(subset(val.chats, hold))
        raw_predictions.extend(subset(raw, hold))
        service_predictions.extend(subset(revised, hold))
    print_scores("Plain cutoffs, validation CV", f1(pooled_chats, raw_predictions))
    print_scores("Service calibration, validation CV", f1(pooled_chats, service_predictions))


def finalize(val, test, tree_scores, neural_scores, tuning, evaluation, output, *, qwen_python=None):
    val_scores, test_scores = tree_scores
    eval_chats = subset(val.chats, evaluation)
    tree_ranked = rank(val, val_scores)
    thresholds = select_thresholds(val.chats, tree_ranked, tuning)
    tree_val = classify(val.chats, tree_ranked, thresholds)
    print_scores("Trees", f1(eval_chats, subset(tree_val, evaluation)))
    if neural_scores is not None:
        neural_val, neural_test = neural_scores
        val_components = (val_scores, neural_val)
        test_components = (test_scores, neural_test)
        neural_ranked = rank(val, neural_val)
        neural_limits = select_thresholds(val.chats, neural_ranked, tuning)
        neural_predictions = classify(val.chats, neural_ranked, neural_limits)
        print_scores("RuBERT", f1(eval_chats, subset(neural_predictions, evaluation)))
        weights = (0.0, 0.25, 0.5, 0.75, 1.0)

        def score_weight(weight):
            ranked = rank(val, (1 - weight) * val_scores + weight * neural_val)
            limits = select_thresholds(val.chats, ranked, tuning)
            predictions = classify(val.chats, ranked, limits)
            return np.mean(list(f1(subset(val.chats, tuning), subset(predictions, tuning)).values()))

        weight = max(weights, key=score_weight)
        print(f"RuBERT weight selected on calibration subset: {weight}", flush=True)
        val_scores = (1 - weight) * val_scores + weight * neural_val
        test_scores = (1 - weight) * test_scores + weight * neural_test

    val_ranked = rank(val, val_scores)
    thresholds = select_thresholds(val.chats, val_ranked, tuning)
    val_predictions = classify(val.chats, val_ranked, thresholds)
    test_predictions = classify(test.chats, rank(test, test_scores), thresholds)
    if neural_scores is not None:
        print_scores("Before service calibration", f1(eval_chats, subset(val_predictions, evaluation)))
        if qwen_python is not None:
            from qwen import score_services

            val_components += (score_services(val, val_scores, qwen_python),)
            test_components += (score_services(test, test_scores, qwen_python),)
        val_entries = confidence_features(val, val_scores, val_components, VERTICALS)
        test_entries = confidence_features(test, test_scores, test_components, VERTICALS)
        report_calibration_cv(val, val_ranked, val_entries)
        estimate, cutoff = service_calibrator(val.chats, val_entries, tuning)
        val_predictions = apply_service_calibration(
            val.chats, val_entries, estimate(val_entries), cutoff, val_predictions
        )
        estimate, cutoff = service_calibrator(val.chats, val_entries, np.arange(len(val.chats)))
        test_predictions = apply_service_calibration(
            test.chats, test_entries, estimate(test_entries), cutoff, test_predictions
        )
    print_scores("Final", f1(eval_chats, subset(val_predictions, evaluation)))
    print("Test price counts:", dict(Counter(chat.vertical for chat, price in
          zip(test.chats, test_predictions, strict=True) if price != NONE)), flush=True)
    write_answer(output, test, test_predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--trees-only", action="store_true", help="Skip the RuBERT component")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--qwen-python", type=Path, help="Python executable in a separate MLX environment")
    args = parser.parse_args()
    if args.qwen_python is not None and (args.trees_only or not args.qwen_python.is_file()):
        parser.error("--qwen-python needs a valid Python executable and the full ensemble")
    train, val, test = load_datasets(args.data_dir)
    tuning, evaluation = validation_split(val)
    report_validation(val, evaluation)
    print("Training lexical and tree models", flush=True)
    tree_scores = fit_trees(train, [val, test], args.threads)
    neural_scores = None
    if not args.trees_only:
        from neural import fit_neural

        neural_scores = fit_neural(train, [val, test], args.device)
    finalize(val, test, tree_scores, neural_scores, tuning, evaluation, args.output,
             qwen_python=args.qwen_python)


if __name__ == "__main__":
    main()
