"""Независимая обучаемая модель для сравнения с каскадом."""

import argparse
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from price.evaluation import evaluate
from price.pipeline import save
from price.schema import read_data

PRICE = re.compile(
    r"(?<!\d)\d{1,9}(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?"
    r"(?: *(?:тысяч[аи]?|тыс|млн|т\.р\.|тр|рублей|руб|[кр₽т]))?(?!\d)", re.I,
)
Example = tuple[int, str, str]


def examples(rows: list[dict[str, str]]) -> list[Example]:
    """Собрать фрагменты и по 55 символов контекста с каждой стороны."""
    result = []
    for index, row in enumerate(rows):
        for message in json.loads(row["payload"]):
            if message["side"]:
                continue
            text = re.sub(r"<[^>]+>", lambda m: " " * len(m[0]), message["text"])
            for match in PRICE.finditer(text):
                left = text[max(0, match.start() - 55):match.start()]
                right = text[match.end():match.end() + 55]
                value = match[0]
                feature = f"{row['vertical']} {left} [{value}] {right}"
                result.append((index, value, feature))
    return result


def fit_predict(directory: Path, split: str) -> list[str]:
    """Обучить классификатор на train, выбрать лучший фрагмент выше порога."""
    train = read_data(directory, "train")
    rows = read_data(directory, split)
    samples = examples(train)
    labels = [price == train[i]["target"] for i, price, _ in samples]
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=40000),
        LogisticRegression(C=5, max_iter=300, random_state=42),
    )
    model.fit([text for _, _, text in samples], labels)
    candidates = examples(rows)
    scores = model.predict_proba([text for _, _, text in candidates])[:, 1]
    best = [(0.5, "NONE")] * len(rows)
    for (index, price, _), probability in zip(candidates, scores, strict=True):
        if probability > best[index][0]:
            best[index] = (probability, price)
    return [price for _, price in best]


def main() -> None:
    """Оценить модель или записать её прогноз отдельно от финального."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    rows = read_data(args.data, args.split)
    answers = fit_predict(args.data, args.split)
    if args.split == "val":
        print(evaluate(rows, answers))
    else:
        records = [{"chat_id": r["chat_id"], "baseline": p} for r, p in zip(rows, answers, strict=True)]
        save(records, Path("baseline.csv"), stage="baseline")


if __name__ == "__main__":
    main()
