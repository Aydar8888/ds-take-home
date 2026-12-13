"""Восстановление пропущенного бюджета."""

import re

from .schema import Messages

AMOUNT = (
    r'(?<![\d.,])((?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d{1,7})(?:[.,]\d+)?(?: '
    r'*(?:тысяч[аи]?|тыс|млн|к|рублей|руб|р|₽))?)(?!\w|[.,]\d)'
)
RULES = {
    'available': AMOUNT + r' (?:сейчас )?(?:у меня )?на руках есть\b',
    'desired': 'мне хочется (?:что[ -]то )?около ' + AMOUNT,
    'saved': 'я наскр[её]б (?:вот )?' + AMOUNT,
    'fair': '(?:думаю|считаю),? за ' + AMOUNT + r' (?:это )?норм(?:а|ально)\b',
}


def extract(messages: Messages, category: str) -> tuple[str, str]:
    """Проверить прямые указания бюджета и реакцию продавца."""
    for i, message in enumerate(messages):
        if message['side']:
            continue
        text = message['text'].strip()
        later_number = (
            any((not z['side']
            and re.search(r'\b\d+\b', z['text'])
            for z in messages[i + 1:]))
        )
        for label, pattern in RULES.items():
            match = re.search(pattern, text, re.I)
            if match:
                if label == 'available':
                    amount_value = int(re.match(r'\d+', match[1])[0])
                    later = (
                        int(number)
                        for item in messages[i + 1:] if not item["side"]
                        for number in re.findall(r"\b\d+\b", item["text"])
                    )
                    if any(amount_value < value < amount_value * 2 for value in later):
                        continue
                return (match[1], label)
        if i + 1 == len(messages):
            continue
        reply = next((z['text'].strip().lower() for z in messages[i + 1:i + 3] if z['side']), '')
        match = re.fullmatch(AMOUNT + r'[\]?!., ]*', text, re.I)
        if (
            match
            and (not later_number)
            and messages[i + 1]['side']
            and re.match(r'не ?интересно\b', reply)
            and ('?' in text)
        ):
            return (match[1], 'rejected')
        match = re.search(AMOUNT + ' не больше[.! ]*$', text, re.I)
        if match and re.search('за ' + re.escape(match[1]) + ' можете .{0,30}купить', reply):
            return (match[1], 'limit')
    if category == 'Services':
        for i, message in enumerate(messages[1:-1], 1):
            text = message['text'].strip()
            if (
                not message['side']
                and re.fullmatch(r'\d{2,6}', text)
                and messages[i - 1]['side']
                and re.search(r'\d', messages[i - 1]['text'])
                and (not messages[i + 1]['side'])
                and re.fullmatch('готов[аы]?[.!]?', messages[i + 1]['text'].strip(), re.I)
                and any(
                    item["side"] and re.search(r"\b" + text + " дорог", item["text"], re.I)
                    for item in messages[i + 2:]
                )
            ):
                return (text, 'counter')
    return ('NONE', '')
