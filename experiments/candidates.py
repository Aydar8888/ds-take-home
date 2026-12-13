"""Поиск кандидатов с сохранением исходного текста."""

import math
import re
from collections import Counter
from dataclasses import dataclass

H = r"[^\S\r\n]"
DIGITS = rf"\d+(?:(?:{H}+|[.,’'])\d{{3}}(?!\d))*(?:[.,]\d+)?"
NUMBER = re.compile(rf"(?<!\d){DIGITS}")
TOKEN = re.compile(r"[a-zа-яё]+|\d+|[^\s]", re.I)
LETTERS = "a-zа-яё"
THOUSAND = r"тысяч(?:ами|ах|ам|ей|и|у|а)?|тыщ(?:ами|ах|ам|ей|и|у|а)?|тысч|тыс|т[ыи]с[яе]ч|косар(?:ей|я|ь)|штук[иау]?|к|k|т"
MILLION = r"миллион(?:ов|ами|а)?|м[иие]л[ьл]?ион(?:ов|а)?|лям(?:ов|а|чик|он)?|лимон(?:ов|а)?|млн|милл?|мл|м|m"
CURRENCY = r"руб(?:лями|лей|ля|ль|ли)?|рубл|р|p|рэ|рх|₽|€|\$|у\.?е\.?|евро|доллар(?:ов|а|ы)?|usd|eur|дирхам(?:ов|а)?|тенге"
COMPOUND = rf"т\.?{H}*р|тыс\.?{H}*(?:{CURRENCY})|(?:{THOUSAND}|{MILLION})\.?{H}*(?:{CURRENCY})"
SUFFIXES = [
    re.compile(rf"{H}*(?:{unit})(?![{LETTERS}])", re.I)
    for unit in (THOUSAND, MILLION, CURRENCY, COMPOUND)
]
UNIT_VALUE = [
    (re.compile(rf"^(?:{MILLION})(?:\.|\s|$)", re.I), 1_000_000),
    (re.compile(rf"^(?:{THOUSAND}|{COMPOUND})(?:\.|\s|$)", re.I), 1_000),
]
WORD_PATTERN = re.compile(
    rf"(?<![\w])(?:"
    r"нул[ья]|од(?:ин|на|ну|но)|дв[ае]|тр[иеё]х?|четыре|пят[ьи]|шест[ьи]|сем[ьи]|восем[ьи]|девят[ьи]|"
    r"десят[ьи]|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|"
    r"(?:пять|шесть|семь|восемь)десят|девяносто|сто|двести|триста|четыреста|"
    r"(?:пять|шесть|семь|восемь|девять)сот|тр[ёе]хсот|полтор[аы]|пол(?:тора)?миллиона|"
    r"сот(?:ка|ку|ки|ок|ен|ню|ня)|полтинник|десятк[ау]|единичку|пят[её]рку|пар[уы]|"
    r"двестиписят|пятьсят|мильон|милион|лям|лимон|лямон|"
    rf"{THOUSAND}|{MILLION})(?![\w])",
    re.I,
)
RANGE = re.compile(r"^\s*(?:[-‐‑–—−/]|или\b|до\b|либо\b)\s*$", re.I)
PREFIX_CURRENCY = re.compile(rf"[₽€$]{H}*$")
MODIFIERS = re.compile(rf"{H}+(?:нал\.?|максимум|на{H}+руки|за{H}+квадрат)", re.I)
TERMS = {
    "offer": r"забер|возьм|купл|покуп|приед|предлага|скин|отдад|отда[мшёе]|уступ|продад|соглас|устро|договор|рассмотр|можно|давай|готов",
    "budget": r"бюджет|рассчитыва|макс|предел|потолок|на руках|могу|мало денег|есть только|не больше|не выше|не дороже|до ",
    "shipping": r"доставк|пересыл|пвз|авитодост|почт[аойе]|сдэк|самовывоз",
    "partial": r"залог|предопл|аванс|комисси|первый взнос|в месяц|ипотек|доплат|обмен|в кредит|разниц|скидк|сниз|скинет|скинете|сброс",
    "item": r"километр|\bкм\b|площад|метр|\bм[²2]|размер|год[ау]?\b|\bг\b|пробег|резин|\bgb|\bгб|соток|\bвес|\bкг|дюйм|адрес|номер|артикул|этаж|об[ъь]ем|объявлени",
    "reject": r"дорого|не устро|не готов|не могу|не смогу|не возьм|не куп|не рассматрива|не подходит|отказ|мимо|дороже",
    "confirm": r"соглас|отлично|подходит|устраива|договор|нормально|норм|\bхорошо\b|\bда\b|\bок\b",
    "time": r"час|минут|секунд|дне[йм]|недел|вечер|утро|утра|месяц|сегодня|завтра|\bмин\b",
}
TERMS = {name: re.compile(pattern, re.I) for name, pattern in TERMS.items()}

WORD_VALUES = dict(zip(
    ("один одна одну одно два две три четыре пять шесть семь восемь девять десять "
     "одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать "
     "восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят "
     "восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот "
     "восемьсот девятьсот полтора полторы сотка сотку сотни сотен полтинник").split(),
    [1, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, *range(11, 20),
     *range(20, 100, 10), *range(100, 1000, 100), 1.5, 1.5, 100, 100, 100, 100, 50],
))


@dataclass(frozen=True)
class Span:
    message: int
    start: int
    end: int
    text: str
    amount: float
    scale: int


def amount(text):
    numbers = list(NUMBER.finditer(text.lower()))
    if numbers:
        first = numbers[0]
        compact = re.sub(r"[\s’']", "", first.group())
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", compact):
            compact = compact.replace(".", "").replace(",", "")
        else:
            compact = compact.replace(",", ".")
        try:
            value = float(compact)
        except ValueError:
            value = 0.0
        if not math.isfinite(value):
            value = 0.0
        suffix = text[first.end():].strip().lower()
        scale = next((factor for pattern, factor in UNIT_VALUE if pattern.match(suffix)), 1)
        return value * scale, scale

    total = 0.0
    current = 0.0
    for word in re.findall(r"[а-яё]+", text.lower()):
        scale = next((factor for pattern, factor in UNIT_VALUE if pattern.match(word)), 1)
        if scale > 1:
            total += (current or 1) * scale
            current = 0.0
        else:
            current += WORD_VALUES.get(word, 0)
    return total + current, 1


def spans(text, message):
    offsets = set()

    def add(start, end):
        offsets.add((start, end))
        if end < len(text) and text[end] == "." and text[end - 1].isalpha():
            offsets.add((start, end + 1))

    for match in NUMBER.finditer(text):
        start, end = match.span()
        prefix = PREFIX_CURRENCY.search(text[max(0, start - 8):start])
        starts = [start]
        if prefix:
            starts.append(start - len(prefix.group()))

        ends = {end}
        for suffix in SUFFIXES:
            unit = suffix.match(text, end)
            if unit:
                ends.add(unit.end())
                tail = re.match(rf"{H}+\d{{1,3}}(?!\d)", text[unit.end():])
                if tail and amount(text[start:unit.end()])[1] == 1_000_000:
                    ends.add(unit.end() + tail.end())
        modifier = MODIFIERS.match(text, max(ends))
        if modifier:
            ends.add(modifier.end())
        for begin in starts:
            for finish in ends:
                add(begin, finish)

        components = list(re.finditer(r"\d+", match.group()))
        for component in components:
            if len(components) > 1:
                begin = start + component.start()
                finish = start + component.end()
                add(begin, finish)
                for suffix in SUFFIXES:
                    unit = suffix.match(text, finish)
                    if unit:
                        add(begin, unit.end())

    words = list(WORD_PATTERN.finditer(text))
    for index, word in enumerate(words):
        start, end = word.span()
        add(start, end)
        for following in words[index + 1:index + 5]:
            if not text[end:following.start()].isspace():
                break
            end = following.end()
            add(start, end)
        for suffix in SUFFIXES:
            unit = suffix.match(text, end)
            if unit:
                add(start, unit.end())

    return [
        Span(message, start, end, text[start:end], *amount(text[start:end]))
        for start, end in sorted(offsets)
    ]


def normalize(text):
    return re.sub(r"\d+", "0", text.lower().replace("ё", "е"))


def topics(text):
    return [int(bool(pattern.search(text))) for pattern in TERMS.values()]


def soft_log(value):
    return math.log10(1 + max(0, value))


def word_context(text):
    return TOKEN.findall(normalize(text))


def money_features(messages):
    """Вычислить числовые и текстовые признаки каждого кандидата."""
    if not messages:
        return [], [], []
    texts = [m["text"] or "" for m in messages]
    sides = [m["side"] for m in messages]
    per_message = [spans(text, i) for i, text in enumerate(texts)]
    buyer = [span for i, group in enumerate(per_message) if not sides[i] for span in group]
    if not buyer:
        return [], [], []
    seller = [span for i, group in enumerate(per_message) if sides[i] for span in group]
    seller_texts = [texts[i] for i, side in enumerate(sides) if side]
    seller_joined = " ".join(seller_texts)
    buyer_joined = " ".join(texts[i] for i, side in enumerate(sides) if not side)
    context_by_message = [topics(text) for text in texts]
    counts = Counter(s.text for s in buyer)
    buyer_amounts = sorted(set(s.amount for s in buyer))
    seller_amounts = sorted(set(s.amount for s in seller if s.amount > 0))
    max_buyer = max(buyer_amounts)
    whole_topics = topics(buyer_joined) + topics(seller_joined)
    num_buyers = sides.count(False)
    numerical, textual = [], []

    for span in buyer:
        i = span.message
        here = per_message[i]
        text = texts[i]
        left = text[:span.start]
        right = text[span.end:]
        shape = normalize(span.text)
        alternatives = [s for s in here if s.start == span.start or s.end == span.end]
        neighbor_before = [s for s in here if s.end <= span.start]
        neighbor_after = [s for s in here if s.start >= span.end]
        closest_before = max(neighbor_before, key=lambda s: s.end, default=None)
        closest_after = min(neighbor_after, key=lambda s: s.start, default=None)
        previous = texts[i - 1] if i else ""
        following = texts[i + 1] if i + 1 < len(texts) else ""
        seller_before = next((texts[j] for j in range(i - 1, -1, -1) if sides[j]), "")
        seller_after = next((texts[j] for j in range(i + 1, len(texts)) if sides[j]), "")
        seller_min = min(seller_amounts, default=0)
        seller_max = max(seller_amounts, default=0)
        seller_distance = min((abs(soft_log(span.amount) - soft_log(a)) for a in seller_amounts), default=-1)
        next_char = right[:1]
        prev_char = left[-1:]
        earlier_amount = closest_before.amount if closest_before else 0
        later_amount = closest_after.amount if closest_after else 0
        numerical.append([
            len(span.text), len(shape), len(text), len(messages), num_buyers, len(buyer), len(seller), len(here),
            i, len(messages) - i - 1, i / len(messages), sides[:i].count(False), sides[i + 1:].count(False),
            span.start, len(right), span.start / max(1, len(text)), counts[span.text],
            len(neighbor_before), len(neighbor_after), sum(s.end > span.end and s.start == span.start for s in alternatives),
            sum(s.start < span.start and s.end == span.end for s in alternatives),
            len(buyer_amounts), soft_log(span.amount), soft_log(span.scale), soft_log(max_buyer),
            span.amount / max(1, max_buyer), span.amount == max_buyer, buyer_amounts.index(span.amount),
            len(buyer_amounts) - buyer_amounts.index(span.amount) - 1,
            soft_log(seller_min), soft_log(seller_max), seller_distance, span.amount in seller_amounts,
            span.text in seller_before, span.text in seller_after, span.text in seller_joined,
            soft_log(earlier_amount), soft_log(later_amount),
            bool(closest_before and RANGE.fullmatch(text[closest_before.end:span.start])),
            bool(closest_after and RANGE.fullmatch(text[span.end:closest_after.start])),
            ord(next_char) if next_char and not next_char.isalpha() else int(bool(next_char)),
            ord(prev_char) if prev_char and not prev_char.isalpha() else int(bool(prev_char)),
            next_char.isdigit(), prev_char.isdigit(), span.text[-1:].isalpha(), span.text.isdigit(),
            next_char in {"-", "–", "—", "/", "%", ":", "+"}, prev_char in {"-", "–", "—", "/", ":", "+"},
            re.search(r"[^\w]\s*$", left) is not None, re.match(r"^\s*[^\w\s]", right) is not None,
            span.text != span.text.lower(), "?" in text, "%" in text, "\n" in text,
            sum(ch.isdigit() for ch in span.text), len(re.findall(r"\d+", span.text)),
            min(span.amount, 10_000_000), span.amount % 1000 == 0, span.amount % 100 == 0, span.amount % 10 == 0,
            *context_by_message[i], *topics(left[-45:]), *topics(right[:45]), *topics(previous),
            *topics(following), *topics(seller_before), *topics(seller_after), *whole_topics,
        ])
        textual.append((normalize(left[-140:]), shape, normalize(right[:140]),
                        normalize(previous[-160:]), normalize(following[:160]),
                        normalize(seller_before[-120:]), normalize(seller_after[:120])))
    return buyer, numerical, textual
