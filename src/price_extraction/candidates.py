"""Выделение кандидатов цены в репликах покупателя."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

_NUMBER = r"\d+(?:[.,]\d+|[ \u00a0\u202f]\d{3})*"
_UNIT = r"млн|тысяч[аиу]?|тыс|т\.?р|рублей|рубля|руб|р|к|т|₽"
_PRICE = re.compile(rf"{_NUMBER}(?:[ \u00a0\u202f]?(?:{_UNIT})(?![а-яёa-z]))?", re.IGNORECASE)
_NUMBER_PREFIX = re.compile(_NUMBER)
_SPACE = r"[ \u00a0\u202f]"
_EXTRA_UNITS = r"миллион(?:а|ов)?|лям(?:а|ов)?|мил|мл|м|кк|тыщ(?:а|и|у)?|тыч|рубль|рубли|рублями|\$"
_PRICE_WITH_UNIT = re.compile(
    rf"{_NUMBER}{_SPACE}*(?:\.{_SPACE}*)?(?:{_UNIT}|{_EXTRA_UNITS})(?![а-яёa-z])",
    re.IGNORECASE,
)
_WORD_TOKEN = re.compile(r"\w+")
_RUBLE_WORDS = {"рубль", "рубля", "рублей", "рубли", "руб", "рублями"}
_MONEY_WORDS = set(
    """
    тыща тыщу тыщ тыщи тысяча тысячи тысячу тысяч тысячей
    миллион миллиона миллионов мильон мильона лям ляма лямов полмиллиона
    сотка сотку сотки полтинник полтос десятка десятку
    """.split()
)
_NUMBER_WORDS = _MONEY_WORDS | set(
    """
    ноль один одна одно одну одного одной два две двух три трех четыре четырех
    пять пяти шесть шести семь семи восемь восьми девять девяти десять десяти
    одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать
    семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят
    шестьдесят семьдесят восемьдесят девяносто сто ста двести двухсот триста трехсот
    четыреста четырехсот пятьсот шестисот шестьсот семьсот восемьсот девятьсот
    полтора полторы пару
    """.split()
)


class Message(TypedDict):
    side: bool
    text: str


@dataclass(frozen=True, slots=True)
class PriceCandidate:
    message_index: int
    start: int
    end: int
    text: str


def find_price_candidates(messages: Sequence[Message]) -> list[PriceCandidate]:
    """Вернуть исходные фрагменты и их координаты в порядке реплик и символов."""
    return [
        PriceCandidate(index, match.start(), match.end(), match.group())
        for index, message in enumerate(messages)
        if message["side"] is False
        for match in _PRICE.finditer(message["text"])
    ]


def find_price_candidates_with_variants(
    messages: Sequence[Message], *, extend_units: bool = False
) -> list[PriceCandidate]:
    """Добавить варианты границ и, при необходимости, дополнительные записи единиц."""
    base_candidates = find_price_candidates(messages)
    candidates = set(base_candidates)

    for candidate in base_candidates:
        number = _NUMBER_PREFIX.match(candidate.text)
        if number is not None and number.end() < len(candidate.text):
            candidates.add(
                PriceCandidate(
                    candidate.message_index,
                    candidate.start,
                    candidate.start + number.end(),
                    number.group(),
                )
            )

    if extend_units:
        for index, message in enumerate(messages):
            if message["side"] is False:
                for match in _PRICE_WITH_UNIT.finditer(message["text"]):
                    candidates.add(PriceCandidate(index, match.start(), match.end(), match.group()))

    for candidate in tuple(candidates):
        text = messages[candidate.message_index]["text"]
        if text[candidate.end : candidate.end + 1] == ".":
            end = candidate.end + 1
            candidates.add(
                PriceCandidate(
                    candidate.message_index, candidate.start, end, text[candidate.start : end]
                )
            )

    return sorted(
        candidates, key=lambda candidate: (candidate.message_index, candidate.start, candidate.end)
    )


def find_word_price_candidates(
    messages: Sequence[Message], *, require_money_marker: bool = True
) -> list[PriceCandidate]:
    """Вернуть последовательности числительных из исходных реплик покупателя."""
    candidates = []
    for index, message in enumerate(messages):
        if message["side"] is not False:
            continue
        text = message["text"]
        tokens = list(_WORD_TOKEN.finditer(text))
        words = [token.group().casefold().replace("ё", "е") for token in tokens]
        for start_index, word in enumerate(words):
            if word not in _NUMBER_WORDS:
                continue
            start = tokens[start_index].start()
            if start_index and word in _MONEY_WORDS:
                previous = tokens[start_index - 1]
                gap = text[previous.end() : start]
                if previous.group().isdecimal() and (not gap or gap.isspace()):
                    continue

            has_marker = False
            for end_index in range(start_index, min(start_index + 8, len(words))):
                token = tokens[end_index]
                if end_index > start_index:
                    gap = text[tokens[end_index - 1].end() : token.start()]
                    if not gap.isspace():
                        break
                next_word = words[end_index]
                if next_word in _RUBLE_WORDS:
                    candidates.append(
                        PriceCandidate(index, start, token.end(), text[start : token.end()])
                    )
                    break
                if next_word not in _NUMBER_WORDS:
                    break
                has_marker |= next_word in _MONEY_WORDS
                if has_marker or not require_money_marker:
                    candidates.append(
                        PriceCandidate(index, start, token.end(), text[start : token.end()])
                    )
    return candidates


def find_price_candidates_with_money_words(messages: Sequence[Message]) -> list[PriceCandidate]:
    """Объединить расширенные цифровые и словесные кандидаты с денежным маркером."""
    candidates = set(find_price_candidates_with_variants(messages, extend_units=True))
    candidates.update(find_word_price_candidates(messages))
    return sorted(
        candidates, key=lambda candidate: (candidate.message_index, candidate.start, candidate.end)
    )


_SCALE_AND_CURRENCY = re.compile(
    rf"{_NUMBER}{_SPACE}*(?:\.{_SPACE}*)?"
    rf"(?:тысяч[аиу]?|тысч?|тыщ[аиу]?|миллион(?:а|ов)?|млн|лям(?:а|ов)?|т|к)"
    rf"\.?(?:{_SPACE})*(?:руб(?:лей|ля|ль|ли)?|р|₽)(?!\w)",
    re.IGNORECASE,
)


def find_price_candidates_with_compound_units(
    messages: Sequence[Message],
) -> list[PriceCandidate]:
    """Добавить полные суммы с разрядностью и валютой, сохранив короткие варианты."""
    candidates = set(find_price_candidates_with_money_words(messages))
    for index, message in enumerate(messages):
        if message["side"] is not False:
            continue
        text = message["text"]
        for match in _SCALE_AND_CURRENCY.finditer(text):
            start, end = match.span()
            candidates.add(PriceCandidate(index, start, end, text[start:end]))
            if text[end : end + 1] == ".":
                candidates.add(PriceCandidate(index, start, end + 1, text[start : end + 1]))

    return sorted(
        candidates, key=lambda candidate: (candidate.message_index, candidate.start, candidate.end)
    )
