"""Ключи переписок для проверки дубликатов и разбиения."""

import unicodedata
from collections.abc import Sequence

import pandas as pd

from price_extraction.candidates import Message


def dialogue_key(
    messages: Sequence[Message], *, normalize: bool = False
) -> tuple[tuple[bool, str], ...]:
    """Учитывать роли и порядок реплик и при необходимости нормализовать их текст."""
    if not normalize:
        return tuple((message["side"], message["text"]) for message in messages)
    return tuple(
        (
            message["side"],
            " ".join(unicodedata.normalize("NFC", message["text"]).casefold().split()),
        )
        for message in messages
    )


def prepare_training_dialogues(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Исключить конфликтующие эталоны и совпадения с val, вернуть ключи фолдов."""
    exact_keys = train["payload"].map(dialogue_key)
    conflicting = (
        train.assign(dialogue=exact_keys)
        .groupby(["vertical", "dialogue"])["target"]
        .transform("nunique")
        .gt(1)
    )
    normalized_train = train["payload"].map(lambda messages: dialogue_key(messages, normalize=True))
    normalized_val = validation["payload"].map(
        lambda messages: dialogue_key(messages, normalize=True)
    )
    keep = ~conflicting & ~normalized_train.isin(set(normalized_val))
    return train.loc[keep].reset_index(drop=True), normalized_train.loc[keep].reset_index(drop=True)
