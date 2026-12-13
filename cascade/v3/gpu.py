"""Обучение энкодера на окнах диалога с кандидатами."""

import argparse
import math
import os
import random
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
import torch
from common import load, save
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

PRESETS = {"rubase": "DeepPavlov/rubert-base-cased", "xlmr": "FacebookAI/xlm-roberta-base"}


def tokenize(ds, tok, width=192, limit=None):
    rows, _, _, bounds = ds
    roles = [tok.encode(x, add_special_tokens=False) for x in ("Покупатель:", "Продавец:")]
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
                n for n, (s, e) in enumerate(enc["offset_mapping"][i]) if e > a and s < b and s < e
            ]
            if not hits:
                continue
            left = loc[i] + hits[0]
            right = loc[i] + hits[-1]
            if right - left >= width - 2:
                continue
            offset = max(0, min(((left + right) // 160) * 80 - 48, len(ids) - width + 2))
            offset = max(right - width + 3, min(offset, left))
            windows.setdefault(offset, []).append(
                (int(start + j), left - offset + 1, right - offset + 1)
            )
        for offset, idx in windows.items():
            result.append(
                ([tok.cls_token_id] + ids[offset : offset + width - 2] + [tok.sep_token_id], idx)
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
    return [torch.as_tensor(z, device=device) for z in (tokens, mask, np.asarray(spans))]


class Model(nn.Module):
    def __init__(self, name, dim):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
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
            [states[i, a], states[i, b], states[i, a - 1], states[i, b + 1], features[j]], dim=1
        )
        return self.head(vec).flatten()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("input"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--model", choices=PRESETS, default="rubase")
    parser.add_argument("--encoder")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Invalid batch or epochs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.smoke:
        raise SystemExit("Выбери GPU в Colab")
    data, sig = load(args.input)
    name = args.encoder or PRESETS[args.model]
    cfg = (name, args.batch, args.epochs, args.seed, sig)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    key = f"{args.model}_{args.seed}"
    dest = out / (key + ".npz")
    ckpt = out / (key + ".pt")
    if dest.exists() and not args.smoke:
        with np.load(dest) as f:
            if str(f["config"]) != repr(cfg):
                raise ValueError("Use a new output directory")
        print("Already complete", dest)
        return
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    print(name, device, flush=True)
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    if not tok.is_fast:
        raise ValueError("Fast tokenizer required")
    examples = [tokenize(ds, tok, limit=4 if args.smoke else None) for ds in data]
    print("Windows", list(map(len, examples)), flush=True)
    mean = data[0][1].mean(0)
    scale = data[0][1].std(0).clip(0.1)
    features = [torch.tensor(((ds[1] - mean) / scale).clip(-8, 8), device=device) for ds in data]
    labels = torch.tensor(data[0][2], device=device)
    model = Model(name, len(mean)).to(device)
    optim = torch.optim.AdamW(
        [
            {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": model.head.parameters(), "lr": 4e-4},
        ]
    )
    total = math.ceil(len(examples[0]) / args.batch) * args.epochs
    schedule = get_linear_schedule_with_warmup(optim, total // 10, total)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    first = 0
    if ckpt.exists() and not args.smoke:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        scaler.load_state_dict(state["scaler"])
        schedule.load_state_dict(state["schedule"])
        first = state["epoch"]
        del state
    for epoch in range(first, 1 if args.smoke else args.epochs):
        model.train()
        torch.manual_seed(args.seed + epoch)
        chunks = batches(examples[0], args.batch, random.Random(args.seed + epoch))
        for step, batch in enumerate(chunks, 1):
            tokens, mask, idx = pack(batch, tok.pad_token_id, device)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device == "cuda"):
                logits = model(tokens, mask, idx, features[0])
                loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[idx[:, 0]])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() >= prev:
                schedule.step()
            if step == 1 or step % 100 == 0 or step == len(chunks):
                print(
                    f"Epoch {epoch + 1} batch {step}/{len(chunks)} loss {loss.item():.4f}",
                    flush=True,
                )
        if not args.smoke:
            tmp = ckpt.with_suffix(".tmp")
            torch.save(
                dict(
                    config=cfg,
                    model=model.state_dict(),
                    optim=optim.state_dict(),
                    schedule=schedule.state_dict(),
                    scaler=scaler.state_dict(),
                    epoch=epoch + 1,
                ),
                tmp,
            )
            tmp.replace(ckpt)
    model.eval()
    outputs = []
    with torch.inference_mode():
        for k in (1, 2):
            scores = np.full(len(features[k]), -15.0, np.float32)
            for batch in batches(examples[k], args.batch * 2):
                tokens, mask, idx = pack(batch, tok.pad_token_id, device)
                with torch.autocast("cuda", enabled=device == "cuda"):
                    scores[idx[:, 0].cpu().numpy()] = (
                        model(tokens, mask, idx, features[k]).float().cpu().numpy()
                    )
            if not np.isfinite(scores).all():
                raise ValueError("Bad scores")
            outputs.append(scores)
    if args.smoke:
        print("Smoke OK")
        return
    save(dest, sig, *outputs, config=repr(cfg))
    print("Saved", dest)


if __name__ == "__main__":
    main()
