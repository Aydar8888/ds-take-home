"""Общий порядок кандидатов и признаков для всех моделей."""

import os
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ("artifacts/cpu/v3" if os.getenv("AVITO_CPU") == "1" else "artifacts/v3")
sys.path.insert(0, str(ROOT / "cascade"))
from data import CATEGORIES, NONE, money_features, read  # noqa: E402

EXTRA = [
    re.compile(x, re.I)
    for x in [
        r"\b(?:тысяч[аиу]?|тыс\.?|миллион(?:а|ов)?)\s+\d+(?:[.,]\d+)?(?:\s*(?:тыс|т)\b)?",
        r"(?<!\d)\d+(?:[.,]\d+)?\s*(?:млн\.?|миллион[аов]*|м)\s*\d{1,3}(?:\s*(?:тыс\.?|тыщ|т)\b)?",
        r"(?<!\d)\d+(?:[.,]\d+)?\s*[-–—]\s*\d+(?:[.,]\d+)?(?:\s*(?:тыс|тр|тыщ|руб|млн|к|т)\b)?",
        r"(?<!\d)\d+(?:[.,]\d+)?\s*\+\s*\d{3,}(?!\d)",
        r"(?<!\d)\d+['’]\d{1,2}(?!\d)",
        r"(?<!\d)\d+(?:[.,]\d+)?\s*(?:косар[ья]|тыш|тиш|ть|тысч|т\.?\s*р\.?)(?!\w)",
        r"(?<!\d)\d+[.,]\d+(?!\d)",
    ]
]
UNIT = re.compile(
    r"(?:\s*/\s*(?:мес(?:яц)?|час|сутки)|\s+в\s+(?:месяц|час|сутки)|\s*\+\s*ку)\b", re.I
)


def candidates(chat):
    spans, nums, ctx = money_features(chat.messages)
    result = []
    seen = set()
    for s, x, fields in zip(spans, nums, ctx, strict=True):
        result.append((s.message, s.start, s.end, x, fields))
        seen.add((s.message, s.start, s.end))
    by_msg = {}
    for item in result:
        by_msg.setdefault(item[0], []).append(item)
    for i, parents in by_msg.items():
        text = chat.messages[i]["text"]
        extras = {m.span() for pattern in EXTRA for m in pattern.finditer(text)}
        for _, a, b, _, _ in parents:
            m = UNIT.match(text, b)
            if m and any(ch.isdigit() for ch in text[a:b]):
                extras.add((a, m.end()))
        for a, b in sorted(extras):
            if (i, a, b) in seen or b - a > 48:
                continue
            overlap = [r for r in parents if r[1] < b and r[2] > a]
            if not overlap:
                continue
            parent = max(overlap, key=lambda r: min(r[2], b) - max(r[1], a))
            result.append((i, a, b, parent[3], parent[4]))
    return result, len(spans)


def prepare(chats, split, path):
    nums = []
    labels = []
    rows = []
    summary = {v: [0, 0, 0] for v in CATEGORIES}
    for c in chats:
        options, n = candidates(c)
        spans = []
        texts = []
        for j, (i, a, b, x, _) in enumerate(options):
            m = c.messages[i]
            val = m["text"][a:b]
            if m["side"] or not val.strip():
                raise ValueError(c.id)
            spans.append([i, a, b])
            texts.append(val)
            nums.append(
                [
                    *x,
                    float(j >= n),
                    len(val),
                    len(val) - x[0],
                    *map(float, [c.category == v for v in CATEGORIES]),
                ]
            )
            labels.append(val == c.target)
        if c.target != NONE:
            counts = summary[c.category]
            counts[0] += int(c.target in texts[:n])
            counts[1] += int(c.target in texts)
            counts[2] += 1
        rows.append(
            dict(
                id=c.id,
                category=c.category,
                spans=spans,
                old=n,
                messages=c.messages,
                offer=c.target != NONE,
            )
        )
    path.mkdir(exist_ok=True, parents=True)
    (path / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
    np.savez_compressed(
        path / f"{split}.npz", x=np.array(nums, np.float32), y=np.array(labels, np.float32)
    )
    print(split, len(rows), len(nums), summary, flush=True)
    return summary


def main():
    data = ROOT / "data/raw"
    val, test = [read(data, k) for k in ("val", "test")]
    blocked = {c.group for c in val + test}
    ids = {c.id for c in val + test}
    train = [c for c in read(data, "train") if c.group not in blocked and c.id not in ids]
    path = OUT / "input"
    report = {}
    digest = hashlib.sha256()
    for k, cs in zip(("train", "val", "test"), (train, val, test), strict=True):
        report[k] = prepare(cs, k, path)
        for ext in ("json", "npz"):
            digest.update((path / f"{k}.{ext}").read_bytes())
    (path / "signature.txt").write_text(digest.hexdigest())
    (OUT / "coverage.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
