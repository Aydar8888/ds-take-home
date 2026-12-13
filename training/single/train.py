"""Сравнение всех фрагментов диалога с нулевым логитом NONE."""

import math
import random
import time
import sys
import shutil
from pathlib import Path
import numpy as np
import torch
from common import load
from gpu import Model, tokenize, pack
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

smoke = "--smoke" in sys.argv
device = "cpu" if smoke else "cuda"
torch.manual_seed(723)
torch.set_num_threads(2)
clock = time.monotonic
start = clock()
out = Path("v7_results")
out.mkdir(exist_ok=True)
data, signature = load(Path("input"))
name = "deepvk/RuModernBERT-base"
if smoke:
    from transformers import ModernBertConfig, ModernBertModel, BertTokenizerFast

    tok = BertTokenizerFast(vocab_file="vocab.txt")
    encoder = ModernBertModel(
        ModernBertConfig(
            vocab_size=len(tok),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            pad_token_id=0,
            cls_token_id=1,
            sep_token_id=2,
            attn_implementation="eager",
        )
    )
else:
    assert torch.cuda.is_available(), "Выберите T4"
    print(torch.cuda.get_device_name())
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(name)
    config.reference_compile = False
    encoder = AutoModel.from_pretrained(
        name, config=config, attn_implementation="eager"
    )
model = Model(encoder, data[0][1].shape[1])
if tok.cls_token_id is None:
    tok.cls_token = tok.bos_token
if tok.sep_token_id is None:
    tok.sep_token = tok.eos_token
assert tok.is_fast and tok.cls_token_id is not None and tok.sep_token_id is not None
model.to(device)
mean, std = data[0][1].mean(0), data[0][1].std(0).clip(0.1)
features = [
    torch.tensor(((d[1] - mean) / std).clip(-8, 8), device=device, dtype=torch.float32)
    for d in data
]


def groups(ds, training):
    rows, x, y, b = ds
    windows = tokenize(ds, tok, width=256, limit=40 if smoke else None)
    grouped = {}
    for win in windows:
        i = int(np.searchsorted(b, win[1][0][0], side="right") - 1)
        grouped.setdefault(i, []).append(win)
    result = []
    for i, w in grouped.items():
        ids = [j for _, idx in w for j, _, _ in idx]
        if training and (bool(y[ids].any()) != rows[i]["offer"] or len(w) > 10):
            continue
        result.append(w)
    print("Диалогов с кандидатами", len(result), "окон", sum(map(len, result)))
    return result


sets = [groups(d, i == 0) for i, d in enumerate(data)]


def batches(seq, seed=None):
    seq = list(seq)
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(seq)
    result = []
    for k in range(0, len(seq), 256):
        batch = []
        count = 0
        for group in sorted(seq[k : k + 256], key=lambda g: max(len(w[0]) for w in g)):
            if count + len(group) > 10 and batch:
                result.append(batch)
                batch, count = [], 0
            batch.append(group)
            count += len(group)
        if batch:
            result.append(batch)
    if seed is not None:
        rng.shuffle(result)
    return result


def forward(windows, split):
    tokens, mask, spans = pack(windows, tok.pad_token_id, device)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=not smoke):
        z = model(tokens, mask, spans, features[split]).float()
    return z, spans[:, 0]


labels = torch.tensor(data[0][2], device=device)


def objective(batch):
    windows = [w for g in batch for w in g]
    z, ids = forward(windows, 0)
    lengths = [sum(len(w[1]) for w in g) for g in batch]
    owner = torch.as_tensor(np.repeat(np.arange(len(batch)), lengths), device=device)
    pos = labels[ids].bool()
    scores = z.new_full((len(batch), max(lengths) + 1), -1e4)
    scores[:, 0] = 0
    col = (
        torch.arange(len(z), device=device)
        - torch.tensor(np.repeat(np.cumsum(lengths) - lengths, lengths), device=device)
        + 1
    )
    scores[owner, col] = z
    valid = torch.zeros_like(scores, dtype=torch.bool)
    valid[owner, col] = pos
    valid[:, 0] = ~valid.any(1)
    # Суммируем вероятности всех вхождений правильного ответа.
    ce = scores.logsumexp(1) - scores.masked_fill(~valid, -1e4).logsumexp(1)
    presence = torch.nn.functional.binary_cross_entropy_with_logits(
        scores[:, 1:].logsumexp(1), (~valid[:, 0]).float()
    )
    return ce.mean() + 0.3 * presence


@torch.no_grad()
def infer(split):
    model.eval()
    result = torch.full((len(data[split][1]),), -100.0, device=device)
    for batch in batches(sets[split]):
        windows = [w for g in batch for w in g]
        for i in range(0, len(windows), 10):
            z, ids = forward(windows[i : i + 10], split)
            result[ids] = z
    assert torch.isfinite(result).all()
    return result.cpu().numpy()


epochs = 1 if smoke else 3
opt = torch.optim.AdamW(
    [
        {"params": model.encoder.parameters(), "lr": 2e-5},
        {"params": model.head.parameters(), "lr": 2e-4},
    ],
    weight_decay=0.01,
)
steps = math.ceil(len(batches(sets[0], 723)) / 3) * epochs
scheduler = get_linear_schedule_with_warmup(opt, max(1, steps // 12), steps)
scaler = torch.amp.GradScaler("cuda", enabled=not smoke)
for epoch in range(epochs):
    model.train()
    bs = batches(sets[0], 723 + epoch)
    t = clock()
    for k, batch in enumerate(bs, 1):
        loss = objective(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("loss")
        scaler.scale(loss / min(3, len(bs) - 3 * ((k - 1) // 3))).backward()
        if k % 3 == 0 or k == len(bs):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old:
                scheduler.step()
            opt.zero_grad(set_to_none=True)
        if k == 50 or k % 300 == 0:
            print(
                epoch + 1,
                k,
                len(bs),
                "loss",
                round(loss.item(), 3),
                "мин до конца эпохи",
                round((clock() - t) * (len(bs) - k) / k / 60, 1),
            )

    path = out / f"epoch_{epoch + 1}.npz"
    np.savez_compressed(
        path, val=infer(1), test=infer(2), signature=signature, complete=k == len(bs)
    )
    from compare import compare

    compare(data, out, signature)
    shutil.make_archive("V7_results", "zip", out)
