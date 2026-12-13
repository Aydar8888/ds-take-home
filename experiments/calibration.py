"""Калибровка уверенности и подбор порогов отказа."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def confidence_features(dataset, combined, components, verticals):
    vertical_index = {vertical: i for i, vertical in enumerate(verticals)}
    available = dataset.offsets[1:] > dataset.offsets[:-1]
    numeric = np.zeros((len(dataset.chats), 3 + 3 * len(components)))
    category = np.eye(len(verticals))[[vertical_index[chat.vertical] for chat in dataset.chats]]
    best_spans = []
    for row, (begin, end) in enumerate(zip(dataset.offsets, dataset.offsets[1:])):
        if begin == end:
            best_spans.append("NONE")
            continue
        scores = combined[begin:end]
        winner = int(scores.argmax())
        text = dataset.spans[begin + winner].text
        best_spans.append(text)
        different = np.asarray([s.text != text for s in dataset.spans[begin:end]])
        alternative = max(scores[different], default=scores[winner] - 4.0)
        numeric[row, :3] = scores[winner], np.clip(scores[winner] - alternative, 0, 7), np.log1p(end - begin)
        for part, model_scores in enumerate(components):
            values = model_scores[begin:end]
            difference = max(values[different], default=values[winner] - 4.0)
            start = 3 + part * 3
            numeric[row, start:start + 3] = (
                values[winner], np.clip(values[winner] - difference, -7, 7), values[winner] >= difference
            )
    return best_spans, available, numeric, category


def fit_confidence(data, chats, indices):
    spans, available, numeric, category = data
    fit = np.asarray(indices)[available[indices]]
    correct = np.asarray([spans[i] == chats[i].target for i in fit])
    scaler = StandardScaler().fit(numeric[fit])
    model = LogisticRegression(C=0.15, solver="liblinear", random_state=723)

    def inputs(features, vertical):
        main = scaler.transform(features)
        interaction = 0.35 * (main[:, :2, None] * vertical[:, None, :]).reshape(len(main), -1)
        return np.column_stack((main, vertical, interaction))

    model.fit(inputs(numeric[fit], category[fit]), correct)

    def predict(entries):
        _, active, num, cat = entries
        scores = np.zeros(len(active))
        if active.any():
            features = inputs(num[active], cat[active])
            logits = (features * model.coef_[0]).sum(axis=1) + model.intercept_[0]
            scores[active] = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
        return scores

    return predict


def expected_cutoffs(chats, data, probability, indices, verticals):
    _, available, _, _ = data
    thresholds = {}
    for vertical in verticals:
        group = [i for i in indices if chats[i].vertical == vertical]
        true_count = sum(chats[i].target != "NONE" for i in group)
        sorted_scores = np.sort([probability[i] for i in group if available[i]])[::-1]
        if not len(sorted_scores):
            thresholds[vertical] = 1.0
            continue
        expected_f1 = 2 * np.cumsum(sorted_scores) / (true_count + np.arange(1, len(sorted_scores) + 1))
        index = int(expected_f1.argmax())
        thresholds[vertical] = sorted_scores[index]
        if index + 1 < len(sorted_scores):
            thresholds[vertical] = (sorted_scores[index] + sorted_scores[index + 1]) / 2
    return thresholds


def apply_service_calibration(chats, data, probability, cutoff, predictions):
    spans, available, _, _ = data
    result = list(predictions)
    for i, chat in enumerate(chats):
        if chat.vertical == "Services":
            result[i] = spans[i] if available[i] and probability[i] >= cutoff else "NONE"
    return result
