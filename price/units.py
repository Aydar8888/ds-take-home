"""Верхняя граница и запись единиц."""

import re

NUMBER = r'(?<![\d.,])([1-9]\d{0,5})(?![\d]|[.,]\d)'
UNIT = r'(?: *(?:тыс(?:яч)?|тр|т\.? *р|к|т|руб|р))?'
TOKEN = re.compile('(' + NUMBER + UNIT + r')(?!\w)', re.I)


def refine(buyer: list[str], price: str) -> tuple[str, str]:
    """Уточнить предел торга и сохранить исходное написание."""
    original = re.fullmatch(r'([1-9]\d{0,5})(?:[. ]000|' + UNIT + ')', price, re.I)
    if not original:
        return (price, '')
    value = int(original[1])
    found = [(i, text, match) for i, text in enumerate(buyer) for match in TOKEN.finditer(text)]
    own = [i for i, text in enumerate(buyer) if re.search(r'(?<!\d)' + re.escape(price) + r'(?!\w)', text)]
    if not own:
        return (price, '')
    for i, text, match in reversed(found):
        candidate = match[1]
        left = text[:match.start()].lower().strip()
        right = text[match.end():].lower().strip(' ,.!?')
        if (
            value >= 10
            and value < int(match[2]) <= value * 1.5
            and (i >= min(own))
            and candidate.isdigit()
        ):
            if re.search('максимум$', left) and (not right) and (price in text[:match.start()]):
                return (candidate, 'cap')
            if re.match(r'(это )?максим\w*[,]? что (я )?могу предложить', right):
                return (candidate, 'ceiling')
            if re.search('(?:заберу|возьму|куплю) за$', left) and (not right) and (i > min(own)):
                return (candidate, 'commit')
            if re.search('могу купить(?: ещё| еще)?$', left) and re.match('найду', right):
                return (candidate, 'increase')
    same = [match[1] for i, text, match in found if int(match[2]) == value]
    if price not in same or len(set(same)) != 2:
        return (price, '')
    candidate = next((a for a in same if a != price))
    if (
        not price.isdigit() and not candidate.isdigit()
        and candidate.replace(' ', '') == price.replace(' ', '')
        and (same[0] == candidate)
    ):
        return (candidate, 'spacing')
    if price.isdigit() and re.fullmatch(r'\d+(?:к|т|т р|тр)', candidate, re.I):
        for i, text, match in found:
            if match[1] != candidate:
                continue
            confirmed = any(
                re.fullmatch(price + r"(?:\s+(?:готов[аы]?|только|забер[уёе]м?))?[.!?]*", y.strip(), re.I)
                for y in buyer
            )
            if not confirmed and not re.search("пробег|ремонт|доплат|скидк|км|уступите", text, re.I):
                return (candidate, 'unit')
    return (price, '')
