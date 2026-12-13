"""TF-IDF и логистическая регрессия для выбора цены."""

from collections.abc import Callable, Iterable, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

_CONTEXT_FEATURES = ["context", "dialogue_features"]


def dialogue_sample_weights(dialogue_index: pd.Series, exponent: float) -> pd.Series:
    """Ослабить вклад диалогов с большим числом кандидатов, сохранив средний вес 1."""
    sizes = dialogue_index.groupby(dialogue_index, sort=False).transform("size")
    weights = sizes.astype(float).pow(-exponent)
    return weights / weights.mean()


def candidate_transformer(candidates: pd.DataFrame):
    """Создать преобразователь признаков и выбрать его входные колонки."""
    vectorizers = FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            (
                "chars",
                TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=45000),
            ),
        ]
    )
    if "dialogue_features" in candidates:
        transformer = ColumnTransformer(
            [
                ("text", vectorizers, "context"),
                ("dialogue", DictVectorizer(), "dialogue_features"),
            ],
            sparse_threshold=1.0,
        )
        inputs = candidates[_CONTEXT_FEATURES]
    else:
        transformer = vectorizers
        inputs = candidates["context"]

    return transformer, inputs


def fit_candidate_classifier(
    candidates: pd.DataFrame, targets: pd.Series, *, dialogue_weight_exponent: float = 0
) -> Pipeline:
    """Обучить классификатор точного совпадения с эталоном в диалоге."""
    transformer, inputs = candidate_transformer(candidates)
    model = Pipeline(
        [
            ("tfidf", transformer),
            ("classifier", LogisticRegression(solver="liblinear", max_iter=500, random_state=42)),
        ]
    )
    expected = targets.loc[candidates["dialogue_index"]].to_numpy()
    labels = candidates["candidate_text"].to_numpy() == expected
    if dialogue_weight_exponent:
        weights = dialogue_sample_weights(candidates["dialogue_index"], dialogue_weight_exponent)
        return model.fit(inputs, labels, classifier__sample_weight=weights.to_numpy())
    return model.fit(inputs, labels)


def rank_candidates(
    model: Pipeline, candidates: pd.DataFrame, dialogue_index: pd.Index
) -> pd.DataFrame:
    """Вернуть лучший фрагмент и оценки двух разных ответов для каждого диалога."""
    positions = [column for column in ("message_index", "start", "end") if column in candidates]
    ranked = candidates[["dialogue_index", "candidate_text", *positions]].copy()
    if candidates.empty:
        ranked["score"] = []
    else:
        inputs = (
            candidates[_CONTEXT_FEATURES]
            if isinstance(model.named_steps["tfidf"], ColumnTransformer)
            else candidates["context"]
        )
        ranked["score"] = model.predict_proba(inputs)[:, 1]
    ordered = ranked.sort_values("score", ascending=False, kind="stable").drop_duplicates(
        ["dialogue_index", "candidate_text"]
    )
    best = (
        ordered.drop_duplicates("dialogue_index")
        .set_index("dialogue_index")
        .reindex(dialogue_index)
    )
    second = ordered.loc[ordered["dialogue_index"].duplicated()].drop_duplicates("dialogue_index")
    best["runner_up_score"] = (
        second.set_index("dialogue_index")["score"].reindex(dialogue_index).fillna(0.0)
    )
    best["candidate_text"] = best["candidate_text"].fillna("NONE")
    return best


def adjust_candidate_scores(ranked: pd.DataFrame, penalty: float) -> pd.DataFrame:
    """Вычесть часть оценки второго ответа из оценки лучшего кандидата."""
    return ranked.assign(score=ranked["score"] - penalty * ranked["runner_up_score"])


def predict_prices(ranked: pd.DataFrame, threshold: float | pd.Series) -> pd.Series:
    """Вернуть фрагмент при достаточной оценке, иначе NONE. Пороги Series идут по индексу диалогов."""
    return ranked["candidate_text"].where(ranked["score"].ge(threshold), "NONE")


def rank_out_of_fold(
    candidates: pd.DataFrame,
    targets: pd.Series,
    folds: Iterable[tuple[Sequence[int], Sequence[int]]],
    *,
    fit_model: Callable[[pd.DataFrame, pd.Series], Pipeline] = fit_candidate_classifier,
) -> pd.DataFrame:
    """Обучить модели по фолдам и получить оценки для всех отложенных диалогов."""
    predictions = []
    for fit_positions, heldout_positions in folds:
        fit_index = targets.index.take(fit_positions)
        heldout_index = targets.index.take(heldout_positions)
        fit_candidates = candidates.loc[candidates["dialogue_index"].isin(fit_index)]
        heldout_candidates = candidates.loc[candidates["dialogue_index"].isin(heldout_index)]
        model = fit_model(fit_candidates, targets.loc[fit_index])
        predictions.append(rank_candidates(model, heldout_candidates, heldout_index))
    return pd.concat(predictions).reindex(targets.index)
