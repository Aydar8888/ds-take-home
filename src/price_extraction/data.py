"""Загрузка диалогов из исходных CSV."""

import json
from pathlib import Path

import pandas as pd


def load_dialogues(path: Path) -> pd.DataFrame:
    """Прочитать один CSV и преобразовать payload в список сообщений."""
    dialogues = pd.read_csv(
        path,
        dtype={"chat_id": "string", "target": "string"},
        keep_default_na=False,
        encoding="utf-8",
    )
    dialogues["payload"] = dialogues["payload"].map(json.loads)
    return dialogues
