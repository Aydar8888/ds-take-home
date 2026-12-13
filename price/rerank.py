"""Согласование вариантов двух ранжировщиков."""

import re

from .schema import Messages


def decide(old: str, new: str, score: float, v7: str, v8: str, messages: Messages) -> str:
    """Сохранить позднее встречное предложение при расхождении моделей."""
    if old == new or 'NONE' in (old, new):
        return old
    if v8 != new and (not (v7 == new and score >= 0.7)):
        return old
    previous = False
    for m in messages:
        if m['side']:
            continue
        text = m['text']
        if (
            previous
            and re.search(r'(?:давайте|предлагаю|может)\s+(?:за\s+)?' + re.escape(old) + r'(?!\d)', text, re.I)
        ):
            return old
        previous |= new in text
    return new
