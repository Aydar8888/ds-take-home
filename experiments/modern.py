"""Обучение извлечению границ и наличию цены. Выравнивание и декодер адаптированы из avito-buyer-max-price-extraction-main."""

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.model import ModernBertPriceExtractor,compute_weighted_loss
from experiments.augment import load, rewrite
from src.core import (
    BucketBatchSampler,
    amp_dtype,
    collate_batch,
    decode_records_to_df,
    predict_logits_for_records,
    prepare_records,
    set_seed,
)
from src.metrics import (
    compute_macro_f1,
    load_csv_strict,
    save_submission,
    validate_submission,
)


def extend(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        a = rewrite(r.payload, r.target)
        if a:
            rows.append(
                dict(
                    chat_id="aug_" + r.chat_id,
                    vertical=r.vertical,
                    payload=a[0],
                    target=a[1],
                )
            )
    print("Augmented", len(rows))
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def ranking(start: torch.Tensor, end: torch.Tensor, sp: torch.Tensor, ep: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:

    def term(x, t):
        x = x.float()
        i = t.clamp_min(0).unsqueeze(1)
        other = x.scatter(1, i, -1e4).amax(1)
        return torch.nn.functional.softplus(other - x.gather(1, i).squeeze(1))

    return ((term(start, sp) + term(end, ep)) * valid).sum() / (
        2 * valid.sum().clamp_min(1)
    )


def run(a: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu" and not a.smoke:
        raise RuntimeError("Enable GPU")
    set_seed(723)
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    tr, va = load()
    if a.smoke:
        tr = tr.iloc[:16]
        va = va.groupby("vertical").head(5).reset_index(drop=True)
    if a.augment:
        tr = extend(tr)
    print("Rows", len(tr), len(va), "device", dev, amp_dtype())
    tok = AutoTokenizer.from_pretrained(a.encoder, use_fast=True)
    assert tok.is_fast
    train = prepare_records(tr, tok, a.length)
    val = prepare_records(va, tok, a.length, False)
    weights = tr.vertical.value_counts()
    for r in train:
        r["sample_weight"] = len(tr) / (4 * weights[r["vertical"]])
    sampler = BucketBatchSampler(
        [len(r["input_ids"]) for r in train], a.batch, seed=723
    )
    accum = max(1, 32 // a.batch)
    model = ModernBertPriceExtractor(a.encoder).to(dev)

    def predict(recs):
        logits = predict_logits_for_records(
            model, recs, tok.pad_token_id, a.batch * 2, dev
        )
        return decode_records_to_df(recs, *logits)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
    total = math.ceil(len(sampler) / accum) * a.epochs
    sch = get_cosine_schedule_with_warmup(opt, max(1, total // 10), total)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=dev.type == "cuda" and amp_dtype() == torch.float16,
        init_scale=128,
    )
    checkpoint = dest / "state.pt"
    first = 0
    if (dest / "weights.pt").exists():
        model.load_state_dict(
            torch.load(dest / "weights.pt", map_location="cpu", weights_only=True)
        )
        first = a.epochs
        print("Loaded final weights")
    if checkpoint.exists() and first == 0:
        st = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert st["config"] == vars(a)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        if scaler.is_enabled() and st["scale"]:
            scaler.load_state_dict(st["scale"])
        first = st["epoch"]
        del st
    for epoch in range(first, a.epochs):
        model.train()
        sampler.set_epoch(epoch)
        set_seed(723 + epoch)
        opt.zero_grad(set_to_none=True)
        start = time.monotonic()
        for i, indices in enumerate(sampler):
            b = collate_batch([train[j] for j in indices], tok.pad_token_id)
            ids, mask, sp, ep, h, w, v = [
                b[k].to(dev)
                for k in [
                    "input_ids",
                    "attention_mask",
                    "start_pos",
                    "end_pos",
                    "has_price",
                    "sample_weight",
                    "valid_mask",
                ]
            ]
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=dev.type == "cuda"):
                s, e, c = model(ids, mask)
                loss = compute_weighted_loss(s, e, c, sp, ep, h, w, v) + 0.15 * ranking(
                    s, e, sp, ep, v
                )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            scaler.scale(
                loss / min(accum, len(sampler) - i // accum * accum)
            ).backward()
            if (i + 1) % accum == 0 or i + 1 == len(sampler):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old:
                    sch.step()
                opt.zero_grad(set_to_none=True)
            if i % 100 == 0:
                print(
                    f"Epoch {epoch + 1} batch {i + 1}/{len(sampler)} loss {loss.item():.3f} ETA epoch {(time.monotonic() - start) * (len(sampler) - i - 1) / (i + 1) / 60:.1f} min"
                )
        num = epoch + 1
        pred = predict(val)
        pred.to_csv(dest / f"val_{num}.csv", index=False)
        m = compute_macro_f1(va, pred[["chat_id", "target_price"]])
        print("VAL", num, m)
        (dest / f"val_{num}.json").write_text(json.dumps(m, indent=2, default=float))
        if num < a.epochs:
            torch.save(
                dict(
                    config=vars(a),
                    epoch=num,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    scale=scaler.state_dict(),
                ),
                dest / "state.tmp",
            )
            (dest / "state.tmp").replace(checkpoint)
        else:
            torch.save(model.state_dict(), dest / "weights.tmp")
            (dest / "weights.tmp").replace(dest / "weights.pt")
            checkpoint.unlink(missing_ok=True)
    if Path("data/raw/test.csv").exists():
        ts = load_csv_strict("data/raw/test.csv")
        pred = predict(prepare_records(ts, tok, a.length, False))
        pred.to_csv(dest / "test_scores.csv", index=False)
        save_submission(pred, dest / "answer.csv")
        validate_submission(dest / "answer.csv", "data/raw/test.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="deepvk/RuModernBERT-base")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
