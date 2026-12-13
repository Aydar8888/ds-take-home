"""Формат исходных данных и промежуточных оценок."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
DIGESTS = {
    "train": "d080e8643ba77a07695884f225c2cf0c6b147b4cae0d21407e7f485c519ccba0",
    "val": "bc8290abd98c2aeb6e24664a41bf68c78aadadb007fb630d0db62a006818c040",
    "test": "63ecd0e7b11a333849eb7d640705aeecc83c4462d8a6c16a92d4bae2939e76fa",
}


class Message(TypedDict):
    """Продавцу соответствует True, покупателю — False."""

    text: str
    side: bool


Messages = list[Message]
Span = list[int]


class Dialogue(TypedDict):
    """Исходная запись с границами кандидатов в сообщениях."""

    messages: Messages
    category: str
    spans: list[Span]


class Scores(TypedDict):
    """Оценки моделей без исходного текста."""

    spans: list[Span]
    models: list[Span | None]
    folds: list[Span | None]
    candidate: Span | None
    probability: float
    neighbors: list[list[int]]
    similarity: float


def read_data(directory: Path, split: str) -> list[dict[str, str]]:
    """Проверить порядок и содержимое диалогов независимо от переносов строк CSV."""
    with (directory / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    digest = hashlib.sha256()
    for row in rows:
        fields = [row["chat_id"], row["vertical"], json.loads(row["payload"])]
        digest.update(json.dumps(fields, sort_keys=True).encode())
    if digest.hexdigest() != DIGESTS[split]:
        raise ValueError(f"Проверьте содержимое и порядок строк в {split}.csv")
    return rows


def load_scores(split: str) -> list[Scores]:
    """Прочитать числовой кэш в порядке строк исходного файла."""
    with gzip.open(ROOT / "assets" / f"{split}.json.gz", "rt") as stream:
        return json.load(stream)


def fragment(messages: Messages, span: Span | None) -> str:
    """Извлечь подстроку покупателя с сохранением регистра и пробелов."""
    if span is None:
        return "NONE"
    index, start, end = span
    message = messages[index]
    if message["side"] or not 0 <= start < end <= len(message["text"]):
        raise ValueError("Некорректная позиция кандидата")
    return message["text"][start:end]
