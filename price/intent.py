"""Проверка намерения покупателя."""

import re

from .schema import Dialogue, Messages


def reason(left: str, right: str, echoed: bool) -> str:
    """Определить причину отказа по контексту числа."""
    if re.search(r'(?:больше|свыше|дороже|выше|максимум|предел)\W*$', left):
        return ''
    if re.match(
        r'^[\s,!.–—-]*(?:я |мы |мне |нам )?(?:не (?:осил|'
        r'потян|готов[аы]? (?:столько|платить))|слишком дорого)',
        right,
    ):
        return 'refused'
    if re.search(r'(не ?хило|огого|ого себе|ничего себе|дороговато|слишком дорого)\W*$', left):
        return 'reaction'
    if echoed and re.search('повеселили|смешно|шутите|издеваетесь', right):
        return 'echo'
    if re.search(r'(?:получить|взять|оформить|выдать)\s+(?:авто)?кредит\W*(?:на сумму\s*)?$', left):
        return 'loan'
    if (
        re.search(r'\b(?:нет|отказ|не устраивает)\b', left)
        and re.search(
            r'(?:мне|нам|другие|других|уже).{0,30}(?:предложили|'
            r'предлагали|насчитали|оценили)\s*(?:за|в)?\s*$',
            left,
        )
        and (not re.search('готов|соглас|устро|можете|сделаете', right))
    ):
        return 'other_offer'
    return ''


def reject(messages: Messages, price: str) -> str:
    """Проверить каждое упоминание суммы в репликах покупателя."""
    if price == 'NONE':
        return ''
    reasons = []
    for i, m in enumerate(messages):
        if m['side']:
            continue
        for match in re.finditer(re.escape(price), m['text']):
            a, b = match.span()
            left = m['text'][:a].lower()[-80:]
            right = m['text'][b:].lower()[:80]
            echoed = any((p['side'] and price in p['text'] for p in messages[max(0, i - 3):i]))
            reasons.append(reason(left, right, echoed))
    return reasons[0] if reasons and all(reasons) else ''


def recover(row: Dialogue, alternative: str) -> str:
    """Вернуть однозначное предложение при пропуске модели."""
    options = set()
    for m, a, b in row['spans']:
        msg = row['messages'][m]['text']
        price = msg[a:b]
        if not re.search(r'\d', price):
            continue
        left, right = (msg[:a].lower()[-60:], msg[b:].lower()[:55])
        if re.search(r'\d[., ]?$', left) or re.match(r'^[.,]?\d|^\s*\d{3}\b', right):
            continue
        if (
            re.search('как будто|вы сказали|что могу предложить|по стенам', left)
            or re.match(r'^\s*(?:месяц|дн[яей]|час|минут|процент|%|м²|кв\.|шт\b|\.\s+[А-Яа-я])', msg[b:])
            or re.match(r'^[.,]\s*\d', right)
        ):
            continue
        # Например, «40» уже входит в более полный фрагмент «тысяч 40».
        nested = any(
            k == m and start <= a and end >= b and (start < a or end > b)
            and re.fullmatch(r"(?:тысяч[аи]?|тыс\.?)\s+\d+", msg[start:end], re.I)
            for k, start, end in row["spans"]
        )
        if nested:
            continue
        limit = (
            re.match(r'^\s*(?:это\s+)?(?:потолок|край края|уложитьс[яь]|максимум\b)', right)
            or re.search(
                r'(?:могу предложить|готов[аы]? (?:купить за|'
                r'заплатить|на)|бюджет на услугу до)\s*:?\s*$',
                left,
            )
        )
        deal = (
            price == alternative
            and (re.search(r'(?:прим[её]те|забер[её]те|выкупите|отдадите|сделаете) за\s*$', left)
            or re.match('^[, ]*торг уместен', right))
        )
        if limit or deal:
            options.add(price)
    if len(options) == 1:
        price = options.pop()
        if not reject(row['messages'], price):
            return price
    return 'NONE'
