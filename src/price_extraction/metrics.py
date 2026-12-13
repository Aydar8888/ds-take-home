"""Посимвольная оценка предсказаний по вертикалям."""

import pandas as pd


def exact_match_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """Посчитать precision, recall и F1 по колонкам vertical, target, target_price."""
    required = predictions[["vertical", "target", "target_price"]]
    if required.isna().any().any():
        raise ValueError("В разметке и предсказаниях не должно быть пропусков. Используйте NONE.")

    predicted_price = required["target_price"].ne("NONE")
    reference_price = required["target"].ne("NONE")
    correct_price = predicted_price & required["target_price"].eq(required["target"])
    counts = (
        pd.DataFrame(
            {
                "vertical": required["vertical"],
                "matched": correct_price,
                "predicted": predicted_price,
                "reference": reference_price,
            }
        )
        .groupby("vertical")
        .sum()
    )

    counts["precision"] = counts["matched"].div(counts["predicted"]).fillna(0)
    counts["recall"] = counts["matched"].div(counts["reference"]).fillna(0)
    counts["f1"] = (2 * counts["matched"]).div(counts["predicted"] + counts["reference"]).fillna(0)
    return counts


def candidate_error_counts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Разложить ошибки по генерации, выбору кандидата и порогу."""
    wrong = predictions["target_price"].ne(predictions["target"])
    has_reference_price = predictions["target"].ne("NONE")
    has_exact_candidate = predictions["has_exact_candidate"]
    top_is_exact = predictions["candidate_text"].eq(predictions["target"])
    return (
        pd.DataFrame(
            {
                "vertical": predictions["vertical"],
                "Цена вместо NONE": wrong & ~has_reference_price,
                "Эталон вне списка": wrong & has_reference_price & ~has_exact_candidate,
                "Лучший кандидат неверный": (
                    wrong & has_reference_price & has_exact_candidate & ~top_is_exact
                ),
                "Порог отклонил эталон": (
                    wrong & has_reference_price & has_exact_candidate & top_is_exact
                ),
            }
        )
        .groupby("vertical")
        .sum()
    )
