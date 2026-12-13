"""Обучение извлечению фрагментов только из реплик покупателя."""

import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path

os.environ["USE_TF"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from data import NONE, read
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


def windows(c, tok, length=320):
    text = ""
    regions = []
    for m in c.messages:
        text += "\n" + ("Продавец: " if m["side"] else "Покупатель: ")
        if not m["side"]:
            regions.append((len(text), len(text) + len(m["text"])))
        text += m["text"]
    q = c.category + ". Какую максимальную цену готов заплатить покупатель?"
    z = tok(
        q,
        text,
        truncation="only_second",
        max_length=length,
        stride=48,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    rows = []
    for k, ids in enumerate(z["input_ids"]):
        pos = {}
        for i, ((a, b), s) in enumerate(
            zip(z["offset_mapping"][k], z.sequence_ids(k), strict=True)
        ):
            if s != 1:
                continue
            while a < b and text[a].isspace():
                a += 1
            for r, (l, h) in enumerate(regions):
                if l <= a < b <= h:
                    pos[i] = (a, b, r)
                    break
        if not pos:
            continue
        labels = []
        if c.target != NONE:
            for i, (a, _, r) in pos.items():
                if not text.startswith(c.target, a):
                    continue
                b = a + len(c.target)
                if (text[a].isdigit() and a and text[a - 1].isdigit()) or (
                    text[b - 1].isdigit() and text[b : b + 1].isdigit()
                ):
                    continue
                for j in range(i, i + 20):
                    if j in pos and pos[j][1:] == (b, r):
                        labels.append((i, j))
        rows.append((ids, pos, text, labels))
    return rows


def decode(pos, text, start, end):
    top = {}
    for i, (a, _, r) in pos.items():
        for j in range(i, i + 20):
            if j not in pos or pos[j][2] != r:
                continue
            b = pos[j][1]
            t = text[a:b]
            if not t or len(t) > 64 or not re.search(r"\w", t):
                continue
            v = start[i] + end[j] - start[0] - end[0]
            if v > top.get(t, -1e9):
                top[t] = v
    return top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--batch", type=int, default=6)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    random.seed(723)
    torch.manual_seed(723)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(dev, args.model)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    sets = [read(Path("data/raw"), s) for s in ("train", "val", "test")]
    if args.smoke:
        sets = [s[:6] for s in sets]
    train, val, test = sets
    held = {c.group for c in val + test}
    rows = []
    for name, cs in zip(["train", "val", "test"], sets, strict=True):
        group = []
        cover = total = 0
        for n, c in enumerate(cs):
            if name == "train" and c.group in held:
                continue
            w = windows(c, tok)
            if c.target != NONE:
                total += 1
                if any(x[3] for x in w):
                    cover += 1
                elif name == "train":
                    continue
            group.extend((n, *x) for x in w)
        rows.append(sorted(group, key=lambda x: len(x[1])))
        print(name, len(group), "windows, aligned", cover, "/", total)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(dev)
    B = args.batch

    def batches(group):
        return [group[i : i + B] for i in range(0, len(group), B)]

    def forward(batch):
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x[1]) for x in batch], batch_first=True, padding_value=tok.pad_token_id
        ).to(dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            y = model(input_ids=ids, attention_mask=ids.ne(tok.pad_token_id).long())
        return y.start_logits.float(), y.end_logits.float()

    @torch.inference_mode()
    def predict(group, cs):
        model.eval()
        scores = [{} for _ in cs]
        for batch in batches(group):
            a, b = forward(batch)
            for (n, _, pos, text, _), u, v in zip(batch, a.tolist(), b.tolist(), strict=True):
                for t, s in decode(pos, text, u, v).items():
                    scores[n][t] = max(scores[n].get(t, -1e9), s)
        return {
            c.id: dict(sorted(d.items(), key=lambda x: -x[1])[:12])
            for c, d in zip(cs, scores, strict=True)
        }

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    steps = batches(rows[0])
    accum = math.ceil(24 / B)
    epochs = 1 if args.smoke else 2
    total_steps = epochs * math.ceil(len(steps) / accum)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: min(
            (i + 1) / max(1, total_steps * 0.08),
            max(0, (total_steps - i) / max(1, total_steps * 0.92)),
        ),
    )
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(steps)
        for i, batch in enumerate(steps):
            a, b = forward(batch)
            loss = []
            for k, (_, ids, pos, _, gold) in enumerate(batch):
                keep = [0, *pos]
                pairs = gold or [(0, 0)]
                u, v = zip(*pairs)
                loss.append(
                    (
                        a[k, keep].logsumexp(0)
                        + b[k, keep].logsumexp(0)
                        - (a[k, list(u)] + b[k, list(v)]).logsumexp(0)
                    )
                    / 2
                )
            value = torch.stack(loss).mean()
            if not torch.isfinite(value):
                raise ValueError("nonfinite loss")
            scaler.scale(value / min(accum, len(steps) - i // accum * accum)).backward()
            if (i + 1) % accum == 0 or i + 1 == len(steps):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
            if i % 100 == 0:
                print(epoch, i, len(steps), round(value.item(), 4))
        for name, group, cs in zip(["val", "test"], rows[1:], sets[1:], strict=True):
            d = predict(group, cs)
            path = out / f"{name}_{epoch}.json"
            path.with_suffix(".tmp").write_text(json.dumps(d, ensure_ascii=False, allow_nan=False))
            path.with_suffix(".tmp").replace(path)
            print("Saved", path)


if __name__ == "__main__":
    main()
