"""Сравнение предложений в одном диалоге."""

import re

from .schema import Messages

MONEY = re.compile(
    r'(\d+(?:[.,]\d+)?)\s*(миллион|млн|тысяч[аи]?|'
    r'тыс|[ктk]|тр)?\.?\s*(?:рублей|руб|р|₽)?\.?',
    re.I,
)


def amount(text: str) -> float | None:
    """Оценить порядок суммы для сравнения вариантов."""
    text = text.lower().replace(' ', '')
    match = MONEY.fullmatch(text)
    if not match:
        return None
    amount_value = float(match[1].replace(',', '.'))
    if not amount_value:
        return None
    suffix = match[2]
    if not suffix:
        return amount_value
    multiplier = 1_000_000 if suffix.startswith("м") else 1_000
    return amount_value * multiplier


def select(messages: Messages, old: str, options: set[str]) -> str:
    """Выбрать новое предложение с учётом хода торга."""
    if old == 'NONE':
        return old
    value = amount(old)
    if not value:
        return old
    offers = []
    for j, message in enumerate(messages):
        if message['side']:
            continue
        text = message['text'].lower()
        for candidate in sorted(options):
            if candidate in ('NONE', old):
                continue
            amount_value = amount(candidate)
            if not amount_value:
                continue
            ratio = amount_value / value
            # Внутри торга покупатель может перейти от рублей к тысячам.
            if ratio < 0.01:
                ratio *= 1000
            if ratio > 100:
                ratio /= 1000
            for hit in re.finditer(r'(?<![\d.,])' + re.escape(candidate.lower()) + r'(?!\d|[.,]\d)', text):
                left, right = (text[:hit.start()], text[hit.end():])
                if re.search(r'ошибся\s*хотел\s*$', left):
                    return candidate
                if not 1.0001 < ratio <= 1.6:
                    continue
                if re.search('доплат|доставк|скидк|уже взял|купил за|не дам|обмен|ремонт|смотр[её]ть за', text):
                    continue
                if re.match(r'\s*(?:не |дорог|км|лет|стоит|дают|скин|предлагают|год|дн|выходит)', right):
                    continue
                clear = (
                    re.search(
                        r'(?:могу предложить|\bдам|приеду сегодня '
                        r'за|на лето|крайн[ея]я?|с номерами)\s*$',
                        left,
                    )
                    or re.match(
                        r'\s*(?:подъеду|заберу\b|могу предложить|последняя цена|'
                        r'но это максимум|найду|насобираю|даже набрали сумму)',
                        right,
                    )
                )
                brief = (
                    any(not prev["side"] and old in prev["text"] for prev in messages[:j])
                    and (not left.strip())
                    and re.fullmatch(r'\s*[?)]?\s*', right)
                    and j
                    and messages[j - 1]['side']
                    and re.search('нет|мало|неинтерес|не надо|не отдам', messages[j - 1]['text'], re.I)
                )
                if clear or brief:
                    offers.append((ratio, candidate))
    return max(offers)[1] if offers else old
