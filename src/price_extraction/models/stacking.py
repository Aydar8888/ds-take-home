"""Стек текстовой модели и бустинга для кандидатов цены."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from price_extraction.models.baseline import fit_candidate_classifier


def lexical_scores(model, candidates):
    """Вернуть текстовые оценки всех кандидатов в исходном порядке."""
    return model.predict_proba(candidates[["context", "dialogue_features"]])[:, 1]


def stack_features(candidates, scores):
    """Добавить внутридиалоговые ранги и признаки границ к текстовой оценке."""
    names = candidates["dialogue_index"]
    score = pd.Series(scores, index=candidates.index)
    by_dialogue = score.groupby(names, sort=False)
    text = candidates["candidate_text"]
    features = pd.DataFrame(
        {
            "score": score,
            "gap_from_best": by_dialogue.transform("max") - score,
            "rank": by_dialogue.rank(ascending=False, method="min"),
            "count": text.groupby(names, sort=False).transform("size"),
            "message_index": candidates["message_index"],
            "start": candidates["start"],
            "span_length": text.str.len(),
            "digits": text.str.count(r"\d"),
            "words": text.str.count(r"\w+"),
            "currency": text.str.contains(r"₽|руб|р\.?$", case=False),
            "scale": text.str.contains(r"тыс|млн|лям|[кт]\.?$", case=False),
            "grouped": text.str.contains(r"\d\s+\d"),
            "decimal": text.str.contains(r"\d[.,]\d"),
        }
    )
    rows = candidates["dialogue_features"].tolist()
    if "tree_features" in candidates:
        rows = [
            lexical | structured
            for lexical, structured in zip(rows, candidates["tree_features"], strict=True)
        ]
    return features.join(pd.get_dummies(pd.DataFrame(rows, index=candidates.index)))


def fit_stacker(candidates, targets, inner_folds, *, estimator=None):
    """Обучить метамодель на текстовых оценках, полученных вне фолда."""
    scores = pd.Series(np.nan, index=candidates.index)
    for fit, heldout in inner_folds:
        fit_targets = targets.iloc[fit]
        fit_rows = candidates["dialogue_index"].isin(fit_targets.index)
        heldout_rows = candidates["dialogue_index"].isin(targets.index.take(heldout))
        base = fit_candidate_classifier(candidates.loc[fit_rows], fit_targets)
        scores.loc[heldout_rows] = lexical_scores(base, candidates.loc[heldout_rows])
    if scores.isna().any():
        raise ValueError("Не для всех кандидатов получена внефолдовая оценка.")

    features = stack_features(candidates, scores)
    expected = targets.loc[candidates["dialogue_index"]].to_numpy()
    labels = candidates["candidate_text"].to_numpy() == expected
    if estimator is None:
        estimator = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.07,
            max_leaf_nodes=15,
            min_samples_leaf=35,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=42,
        )
    estimator.fit(features, labels)
    return fit_candidate_classifier(candidates, targets), estimator


def score_stacker(base, stacker, candidates, dialogue_index):
    """Вернуть лучший ответ и его оценки для обеих моделей."""
    scores = lexical_scores(base, candidates)
    features = stack_features(candidates, scores).reindex(
        columns=getattr(stacker, "feature_names_in_", None)
        if hasattr(stacker, "feature_names_in_")
        else stacker.feature_names_,
        fill_value=0,
    )
    stacked = stacker.predict_proba(features)[:, 1]
    ranks = {}
    variants = {"TF-IDF": scores, "Стек": stacked}
    if "tree_features" in candidates:
        variants["Ансамбль 50/50"] = (scores + stacked) / 2
    for name, values in variants.items():
        top = (
            candidates.assign(score=values)
            .sort_values("score", ascending=False, kind="stable")
            .drop_duplicates("dialogue_index")
            .set_index("dialogue_index")[["candidate_text", "score"]]
            .reindex(dialogue_index)
        )
        top["candidate_text"] = top["candidate_text"].fillna("NONE")
        ranks[name] = top
    return ranks
