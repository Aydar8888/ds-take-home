import csv
import json
import re
import sys
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
legacy = ROOT / "experiments" / "automatic"
if (legacy / "candidates.py").exists():
    sys.path.insert(0, str(legacy))
    from candidates import money_features
else:
    money_features = None

CATEGORIES = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
NUMBER = re.compile(r"(?<!\d)\d+(?:[ .,'’\u00a0\u202f]\d{3})*(?:[.,]\d+)?")
UNIT = re.compile(r"\s*(?:тыс(?:яч[аиу]?)?\.?|млн|тр|т\.р\.|[кkт]|руб(?:лей|ля|ль)?|р|₽)(?!\w)", re.I)
WORDS = re.compile(r"\b(?:сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полторы|пять|десять|двадцать|тридцать|сорок|пятьдесят)(?:\s+тысяч[аиу]?)?(?:\s+рублей)?\b", re.I)


@dataclass
class Chat:
    id: str
    category: str
    messages: list
    target: str

    @property
    def group(self):
        return tuple((m["side"], " ".join(m["text"].lower().split())) for m in self.messages)

    @property
    def text(self):
        return self.category + "\n" + "\n".join(
            ("Продавец: " if m["side"] else "Покупатель: ") + m["text"] for m in self.messages)


def read(path, split):
    result = {}
    bad = set()
    with (path / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            messages = json.loads(row["payload"])
            for m in messages:
                if type(m["side"]) is not bool:
                    raise ValueError("Expected boolean side")
                m["text"] = m.get("text") or ""
            chat = Chat(row["chat_id"], row["vertical"], messages,
                        row["target"] if split != "test" else NONE)
            if not chat.id or chat.category not in CATEGORIES or not chat.target:
                raise ValueError(chat.id)
            if chat.id in result:
                if split != "train":
                    raise ValueError("Duplicate ID " + chat.id)
                if result[chat.id] != chat:
                    bad.add(chat.id)
            result[chat.id] = chat
    return [c for c in result.values() if c.id not in bad]


def options(chat, extra=()):

    found = {NONE: []}

    def add(i, start, end):
        m = chat.messages[i]
        text = m["text"][start:end]
        if not m["side"] and text.strip() and text != NONE:
            found.setdefault(text, []).append((i, start, end))

    if money_features:
        for span in money_features(chat.messages)[0]:
            add(span.message, span.start, span.end)
    for i, m in enumerate(chat.messages):
        if m["side"]:
            continue
        text = m["text"]
        for match in NUMBER.finditer(text):
            add(i, *match.span())
            suffix = UNIT.match(text, match.end())
            if suffix:
                add(i, match.start(), suffix.end())
        for match in WORDS.finditer(text):
            add(i, *match.span())
        for match in re.finditer(r"\d+\s*(?:млн|миллион[аов]*)\s*\d+(?:\s*тыс)?", text, re.I):
            add(i, *match.span())
    for span in extra:
        add(*span)
    return {k: sorted(set(v)) for k, v in found.items()}


def write(path, chats, predictions):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for c, price in zip(chats, predictions, strict=True):
            if not price or (price != NONE and not any(
                    not m["side"] and price in m["text"] for m in c.messages)):
                raise ValueError(c.id)
            writer.writerow([c.id, price])
    tmp.replace(path)


def metrics(chats, predictions):
    result = {}
    for category in CATEGORIES:
        pairs = [(c.target, p) for c, p in zip(chats, predictions, strict=True)
                 if c.category == category]
        tp = sum(t == p != NONE for t, p in pairs)
        actual = sum(t != NONE for t, p in pairs)
        emitted = sum(p != NONE for t, p in pairs)
        result[category] = dict(f1=2*tp/max(1, actual+emitted),
                                precision=tp/max(1, emitted), recall=tp/max(1, actual),
                                exact=tp, actual=actual, emitted=emitted)
    result["macro"] = sum(v["f1"] for v in result.values()) / 4
    return result
