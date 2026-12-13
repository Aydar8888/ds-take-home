"""Один проход энкодера для всех фрагментов окна контекста."""

import math
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
import torch
from torch import nn

PRESETS = {
    "rubase": "DeepPavlov/rubert-base-cased",
    "xlmr": "FacebookAI/xlm-roberta-base",
}


def tokenize(ds, tok, width=192, limit=None):
    rows, _, _, bounds = ds
    roles = [
        tok.encode(x, add_special_tokens=False) for x in ("Покупатель:", "Продавец:")
    ]
    result = []
    for row, start in zip(rows, bounds[:-1], strict=True):
        if not row["spans"]:
            continue
        msgs = row["messages"]
        enc = tok(
            [m["text"] for m in msgs],
            return_offsets_mapping=True,
            add_special_tokens=False,
            verbose=False,
        )
        ids = tok.encode(row["category"], add_special_tokens=False) + [tok.sep_token_id]
        loc = []
        for m, tokens in zip(msgs, enc["input_ids"], strict=True):
            ids.extend(roles[int(m["side"])])
            loc.append(len(ids))
            ids.extend(tokens)
            ids.append(tok.sep_token_id)
        windows = {}
        for j, (i, a, b) in enumerate(row["spans"]):
            hits = [
                n
                for n, (s, e) in enumerate(enc["offset_mapping"][i])
                if e > a and s < b and s < e
            ]
            if not hits:
                continue
            left = loc[i] + hits[0]
            right = loc[i] + hits[-1]
            if right - left >= width - 2:
                continue
            offset = max(
                0, min(((left + right) // 160) * 80 - 48, len(ids) - width + 2)
            )
            offset = max(right - width + 3, min(offset, left))
            windows.setdefault(offset, []).append(
                (int(start + j), left - offset + 1, right - offset + 1)
            )
        for offset, idx in windows.items():
            result.append(
                (
                    [tok.cls_token_id]
                    + ids[offset : offset + width - 2]
                    + [tok.sep_token_id],
                    idx,
                )
            )
        if limit and len(result) >= limit:
            break
    return result[:limit]


def batches(examples, size, rng=None):
    seq = examples.copy()
    if rng:
        rng.shuffle(seq)
    parts = []
    for i in range(0, len(seq), size * 40):
        block = sorted(seq[i : i + size * 40], key=lambda x: len(x[0]))
        parts.extend(block[j : j + size] for j in range(0, len(block), size))
    if rng:
        rng.shuffle(parts)
    return parts


def pack(batch, pad, device):
    n = 8 * math.ceil(max(len(x) for x, _ in batch) / 8)
    tokens = np.full((len(batch), n), pad, np.int64)
    mask = np.zeros_like(tokens)
    spans = []
    for i, (x, idx) in enumerate(batch):
        tokens[i, : len(x)] = x
        mask[i, : len(x)] = 1
        spans.extend((j, i, a, b) for j, a, b in idx)
    return [
        torch.as_tensor(z, device=device) for z in (tokens, mask, np.asarray(spans))
    ]


class Model(nn.Module):
    def __init__(self, encoder, dim):
        super().__init__()
        self.encoder = encoder
        self.encoder.get_input_embeddings().requires_grad_(False)
        n = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(4 * n + dim),
            nn.Linear(4 * n + dim, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 1),
        )

    def forward(self, tokens, mask, spans, features):
        states = self.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
        j, i, a, b = spans.T
        vec = torch.cat(
            [
                states[i, a],
                states[i, b],
                states[i, a - 1],
                states[i, b + 1],
                features[j],
            ],
            dim=1,
        )
        return self.head(vec).flatten()
