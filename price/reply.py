"""Ответ на вопрос о цене."""

import re

from .schema import Messages


def recover(
    messages: Messages, category: str, current: str, candidate: str, votes: int, probability: float,
) -> str:
    """Проверить кандидата по ответу о бюджете и голосам моделей."""
    if current != 'NONE' or candidate == 'NONE' or votes > 3 or (probability < 0.1):
        return current
    for index, message in enumerate(messages):
        if message['side']:
            continue
        for hit in re.finditer(r'(?<!\d)' + re.escape(candidate) + r'(?!\d)', message['text']):
            left = message['text'][:hit.start()].lower()
            right = message['text'][hit.end():].lower()
            if (
                re.search('доплат|скидк|предложили|дорого|процент', left)
                or re.match(r'\s*(?:%|час|дн|месяц|операци|шт|м²)', right)
            ):
                continue
            expected = re.search(
                r'(?:думал[аи]?|расс?читывал[аи]?|надеял(?:ся|'
                r'ась))\s+(?:в\s+райо?не|около|на|до)\s*$',
                left,
            )
            interval = (
                category == 'Realty'
                and re.fullmatch(r'\s*(?:макс(?:имум)?\s*)?\d+(?:[.,]\d+)?\s*[-–]\s*', left)
                and (not right.strip(' ?!.'))
                and re.fullmatch(r'\d+(?:[.,]\d+)?', candidate)
            )
            reply = (
                index > 0
                and messages[index - 1]['side']
                and re.search(r'како[йм]\s+бюджет|бюджет.{0,20}расс?чит', messages[index - 1]['text'], re.I)
                and re.fullmatch(r'\s*(?:для начала|до|максимум|в пределах)?\s*', left)
                and (not re.match(r'\s*[-–]\s*\d', right))
            )
            if expected or interval or reply:
                return candidate
    return current
