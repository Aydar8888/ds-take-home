"""Проверка происхождения суммы."""

import re

from .schema import Messages


def reason(text: str, price: str) -> str:
    """Отличить скидку, доплату и чужую цену от предложения."""
    left, _, right = text.lower().partition(price.lower())
    if (
        not re.match(r'\s*за (?:метр|час|штук|кг)', right)
        and re.search(r'скид(?:оч)?к[ауи]\s*(?:буквально\s*)?(?:в|на)?\s*$', left)
    ):
        return 'discount'
    if re.search(r'с (?:вашей|моей) доплатой\s*$', left):
        return 'exchange'
    if (
        re.search(r'(?:ценю|оцениваю) (?:е[её]|его|свою|свой)?\s*в\s*$', left)
        and re.search('обмен|доплат', right)
    ):
        return 'trade_in'
    if re.search(r'вы мне.{0,22}за\s*$', left) and re.match(r'\s*предлагали', right):
        return 'seller_quote'
    if re.match(
        r'\s*(?:(?:выходит за рамки|выше|превышает) (?:моего |нашего )?бюджет|(?:ремонта|'
        r'на ремонт) (?:получается|выходит|обойдётся)|(?:говорят|называют) цен)',
        right,
    ):
        return 'other_cost'
    if re.search(r'на (?:озоне|озон|маркете|вб).{0,45}за\s*$', left) and 'нов' in left:
        return 'comparison'
    if (
        re.search('был запуск|раньше тратил|пробовали', left)
        and re.search(r'бюджет\s*$', left)
        and re.search('за сутки|потратили|ушло', right)
    ):
        return 'past_budget'
    return ''


def reject(messages: Messages, price: str) -> str:
    """Проверить повторные упоминания цены."""
    mentions = (
        [message['text']
        for message in messages if not message['side']
        and re.search(r'(?<!\d)' + re.escape(price) + r'(?!\d)', message['text'])]
    )
    reasons = [reason(text_value, price) for text_value in mentions]
    if reasons and all(reasons):
        return reasons[0]
    trade = any(('обмен' in message['text'].lower() for message in messages))
    if trade and any(re.search("выставлять буду|буду выставлять", text, re.I) for text in mentions):
        return "listing_in_trade"
    if "exchange" in reasons and all(
        why or re.search("хочется|шучу", text, re.I)
        for text, why in zip(mentions, reasons)
    ):
        return "exchange"
    return ''


def offer(messages: Messages) -> str:
    """Извлечь ставку за единицу услуги."""
    choices = set()
    for message in messages:
        if message['side']:
            continue
        text_value = message['text']
        if re.search('дорог|скид|доплат|достав|не готов|предложили', text_value, re.I):
            continue
        for hit in re.finditer(
            r'\b(?:один|одна|одно|каждый|каждая|'
            r'за)\s+[а-яё]+\s+(\d+(?:[.,]\d+)?\s*(?:₽|руб(?:лей)?\b|р\b))',
            text_value, re.I,
        ):
            if re.search('интересно|готовы|возьм[её]тесь|согласны|устроит', text_value, re.I):
                choices.add(hit[1])
    return choices.pop() if len(choices) == 1 else 'NONE'
