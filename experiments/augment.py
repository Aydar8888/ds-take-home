import pandas as pd
import json
import re

from src.data_utils import deduplicate_train
from src.metrics import load_csv_strict


def rewrite(payload: str, target: str) -> tuple[str, str] | None:
    m = re.fullmatch(
        r"([1-9]\d{0,2})(?:[ \u00a0\u202f]?000(?:\s*(?:руб(?:лей)?|₽|р))?|\s*(тысяч[аиу]?|тыс\.?|к|k))",
        target,
        re.I,
    )
    if not m:
        return
    new = m[1] + (" 000" if m[2] else "к")
    msgs = json.loads(payload)
    text = " ".join(x["text"] for x in msgs if not x["side"])
    if text.count(target) != 1 or re.search(r"\d", text.replace(target, "")):
        return
    if not re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", text):
        return
    for x in msgs:
        if not x["side"]:
            x["text"] = x["text"].replace(target, new)
    return json.dumps(msgs, ensure_ascii=False), new


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = deduplicate_train(load_csv_strict("data/raw/train.csv"))
    val = load_csv_strict("data/raw/val.csv")

    def key(p):
        return tuple(
            (x["side"], " ".join(x["text"].lower().split())) for x in json.loads(p)
        )

    blocked = set(val.payload.map(key))
    train = train[
        ~train.chat_id.isin(val.chat_id) & ~train.payload.map(key).isin(blocked)
    ].reset_index(drop=True)
    return train, val
