"""Обучение выбора точного фрагмента или NONE в пределах диалога."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from price_extraction.models.baseline import candidate_transformer


class DialogueChoice(BaseEstimator):
    """Softmax над фрагментами диалога с отдельным вариантом NONE."""

    def fit(self, matrix, groups, exact):
        group_count = int(groups.max()) + 1
        exact_groups = groups[exact]
        none_is_gold = np.bincount(exact_groups, minlength=group_count) == 0

        def objective(weights):
            logits = matrix @ weights[:-1] + weights[-1]
            group_max = np.zeros(group_count)
            np.maximum.at(group_max, groups, logits)
            mass = np.exp(logits - group_max[groups])
            partition = np.bincount(groups, weights=mass, minlength=group_count) + np.exp(
                -group_max
            )

            gold_max = np.where(none_is_gold, 0.0, -np.inf)
            np.maximum.at(gold_max, exact_groups, logits[exact])
            gold_mass = np.exp(logits[exact] - gold_max[exact_groups])
            gold_partition = (
                np.bincount(exact_groups, weights=gold_mass, minlength=group_count) + none_is_gold
            )

            residual = mass / partition[groups]
            residual[exact] -= gold_mass / gold_partition[exact_groups]
            gradient = np.r_[matrix.T @ residual, residual.sum()]
            loss = (group_max + np.log(partition) - gold_max - np.log(gold_partition)).sum()
            return loss + 0.5 * np.dot(weights, weights), gradient + weights

        result = minimize(
            objective,
            np.zeros(matrix.shape[1] + 1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400},
        )
        if not result.success:
            raise RuntimeError(f"Listwise optimization failed: {result.message}")
        self.weights_ = result.x
        return self

    def predict_proba(self, matrix):
        """Оценить фрагмент относительно NONE для подбора порога."""
        scores = expit(matrix @ self.weights_[:-1] + self.weights_[-1])
        return np.column_stack((1 - scores, scores))


def fit_dialogue_choice(candidates: pd.DataFrame, targets: pd.Series) -> Pipeline:
    """Обучить модель по группам кандидатов, маргинализуя точные повторы."""
    transformer, inputs = candidate_transformer(candidates)
    groups, _ = pd.factorize(candidates["dialogue_index"])
    expected = targets.loc[candidates["dialogue_index"]].to_numpy()
    exact = candidates["candidate_text"].to_numpy() == expected
    matrix = transformer.fit_transform(inputs)
    classifier = DialogueChoice().fit(matrix, groups, exact)
    return Pipeline([("tfidf", transformer), ("classifier", classifier)])
