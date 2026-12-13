"""Проверка происхождения цены и разговорные предложения."""

import re

from .schema import Messages


def excluded_transport(text: str, price: str, exchange: bool) -> bool:
    """Отсеять однозначные отказы и суммы для другого объекта."""
    matches = list(re.finditer(r"(?<!\w)" + re.escape(price) + r"(?!\w)", text))
    if len(matches) != 1:
        return False
    hit = matches[0]
    left = text[:hit.start()].lower().strip()
    right = text[hit.end():].lower().strip(" ,.!?")
    if left.endswith("на ходу за") and right.startswith("стоят"):
        return True
    if right.startswith(("же продается", "же продаётся", "продал бы", "я ее сам разберу", "я её сам разберу")):
        return True
    if exchange:
        if re.search(r"автосалон|трейд.?ин", right[:90]) and re.search(r"\d\s*[-–]$", left):
            return True
        return left.endswith("захочет") or right.startswith(
            ("многовато", "слишком много", "слишком дорого")
        )
    return False


def actual_offer(messages: Messages, price: str) -> str:
    """При явном отказе от условной цены найти ответ на вопрос продавца."""
    if not price.isdecimal():
        return price
    buyer = [m["text"].lower() for m in messages if not m["side"]]
    rejected = rf"(?<!\d){price}\s*(?:это )?(?:очень |слишком )?дорого"
    conditional = rf"был[ао]? бы не бит\w*\s+{price}\s+(?:забрал|взял|купил) бы"
    if not all(any(re.search(pattern, x) for x in buyer) for pattern in (rejected, conditional)):
        return price
    for question, reply in zip(messages, messages[1:]):
        if not question["side"] or reply["side"]:
            continue
        if re.search("сколько (?:хочешь|дадите|предложите)", question["text"], re.I):
            hit = re.fullmatch(
                r"(\d{4,})\s+(?:можно посмотреть|готов дать|предлагаю)[.!?]*",
                reply["text"].strip(), re.I,
            )
            if hit and int(hit[1]) < int(price):
                return hit[1]
    return price


def informal(buyer: list[str]) -> str:
    """Восстановить разговорное предложение, если сумма однозначна."""
    if re.search("доплат|обмен|скидк", " ".join(buyer), re.I):
        return "NONE"
    options = set()
    for text in buyer:
        verbal = re.search(
            r"\bза\s+(стольник|полтинник|сотку|пятихатк[уа]|тысячу)"
            r"\s+(?:договоримся|отдадите|заберу|возьму|куплю)", text, re.I,
        )
        prefix = re.fullmatch(
            r"(?:ну\s+)?(тысяч\s+\d{1,3})\s+"
            r"(?:будет интересн[ао]?|готов дать|предложу|могу дать)[.!?]*", text, re.I,
        )
        for match in (verbal, prefix):
            if match:
                options.add(match[1])
        cash = re.search(r"\bза\s+(\d+)ка\s+.{0,25}договори(?:мся|ться)", text, re.I)
        if cash and any(re.search(rf"\b{cash[1]}\s+остал[аои]сь", x, re.I) for x in buyer):
            options.add(cash[1])
    return options.pop() if len(options) == 1 else "NONE"


def review_transport(messages: Messages, price: str) -> str:
    """Проверить, относится ли цена к продаваемой машине."""
    text = " ".join(m["text"].strip() for m in messages if not m["side"])
    exchange = any(re.search("обмен|доплат", m["text"], re.I) for m in messages)
    return "NONE" if excluded_transport(text, price, exchange) else price


def refused(text: str, price: str) -> bool:
    """Проверить единичное упоминание отказа, бартера или прошлой сделки."""
    matches = list(re.finditer(r"(?<!\w)" + re.escape(price) + r"(?!\w)", text))
    if len(matches) != 1:
        return False
    hit = matches[0]
    left = text[:hit.start()].lower().strip()
    right = text[hit.end():].lower().strip(" ,.!?")
    if left.endswith("за") and re.match(r"не (?:дам|заплачу|отдам)\b", right):
        return True
    if left.endswith("сделку на") and re.match(r"вы мне .+ я вам ", right):
        return True
    if re.search(r"(?:приехали|приезжали) за$", left) and re.match("готовы были (?:купить|забрать)", right):
        return True
    return False


def finish(messages: Messages, category: str, price: str) -> str:
    """Уточнить финальное решение без обращения к разметке."""
    buyer = [m["text"].strip() for m in messages if not m["side"]]
    if price == "NONE":
        return informal(buyer)
    if price.lower() in {"тысяч", "миллиона", "миллионов", "рублей"}:
        return "NONE"
    if refused(" ".join(buyer), price):
        return "NONE"
    return actual_offer(messages, price) if category == "Transport" else price
