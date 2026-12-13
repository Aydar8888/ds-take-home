"""Вопросы о бюджете и пересмотр цены."""

import re

from .intent import reject
from .schema import Dialogue

ASK = re.compile(
    r'како[йм]\s+бюджет|бюджет.{0,20}(?:улож|рассчит)|сколько (?:вы )?готов[аы]? '
    r'(?:заплатить|дать|платить|предложить)|на какую сумму (?:вы )?рассчитыва'
)
REVISION = re.compile(
    r'\bхотел[аи]?\b.{0,45}\bно (?:я )?(?:могу|'
    r'готов[аы]?) (?:отдать|взять|купить|забрать) за\s*$'
)
RATE = re.compile(r'^\s*(?:за|ха|/)\s*(?:сутки|час|кг|смену|месяц)\s*\?\s*$')


def refine(row: Dialogue, current: str, veto: str) -> tuple[str, str]:
    """Найти ответ на вопрос продавца или изменение бюджета."""
    messages = row['messages']
    choices = {}
    for index, start, end in row['spans']:
        text = messages[index]['text']
        price = text[start:end]
        left, right = (text[:start].lower(), text[end:].lower())
        if not re.search(r'\d', price) or reject(messages, price):
            continue
        if re.search(r'\d[., ]?$', left) or re.match(r'^(?:[.,]?\d|\s*\d{3}\b)', right):
            continue
        previous = messages[index - 1] if index else None
        asked = previous and previous['side'] and ASK.search(previous['text'].lower())
        if current != 'NONE':
            if current in left and REVISION.search(left) and (not right.strip(' .?!')):
                choices[price] = 'revision'
        elif asked and price == veto:
            choices[price] = 'budget_reply'
        elif row['category'] == 'Services' and (not left.strip()) and RATE.fullmatch(right):
            choices[price] = 'rate_offer'
    if len(choices) == 1:
        return next(iter(choices.items()))
    return (current, '')


def reconsider(row: Dialogue, current: str) -> tuple[str, str]:
    """После отказа проверить более ранние предложения."""
    if current == 'NONE':
        return (current, '')
    messages = row['messages']
    refusals = []
    for i, msg in enumerate(messages):
        if msg['side']:
            continue
        for match in re.finditer(r'(?<!\d)' + re.escape(current) + r'(?!\d)', msg['text']):
            left = msg['text'][:match.start()].lower()
            right = msg['text'][match.end():].lower()
            if re.search(r'(?:выше|свыше|больше|дороже|меньше|ниже)\s*$', left):
                return (current, '')
            if (
                re.search(r'\bскинете\s*$', left)
                and re.fullmatch('[ ?.!,]*', right)
                or (re.match(r'^\s*(?:уступите\s+)?на (?:доставку|транспорт)\b', right)
                and 'уступите' in left + right)
                or (re.search(r'сверху\s*$', left)
                and re.match(r'^\s*доплат', right))
                or re.match(r'^\s*наш[её]л уже\b', right)
            ):
                refusals.append((i, 'expense_or_comparison'))
            elif re.match(
                r'^\s*не (?:готов[аы]?|заберу|возьму|куплю|'
                r'интересно)[.,!\s]*?(?:спасибо|простите|$)',
                right,
            ):
                refusals.append((i, 'declined'))
            else:
                return (current, '')
    if not refusals:
        return (current, '')
    offers = set()
    for index, start, end in row['spans']:
        if index >= refusals[0][0]:
            continue
        text = messages[index]['text']
        left, right = (text[:start].lower(), text[end:].lower())
        if re.search(r'\d[., ]?$', left) or re.match(r'^[.,]?\d', right):
            continue
        if (
            re.match(r'^\s*(?:рассмотрите|предлагаю|заберу|отдадите)', right)
            or (re.search(r'у (?:нас|меня)\s*$', left)
            and re.match(r'^\s*есть\b', right))
        ):
            offers.add(text[start:end])
    if len(offers) == 1:
        return (offers.pop(), 'earlier_offer')
    return ('NONE', refusals[0][1]) if not offers else (current, '')
