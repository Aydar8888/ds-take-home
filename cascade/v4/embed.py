"""Векторизация обезличенных контекстов с помощью E5."""

import hashlib
import json
import os
import re
import time
from pathlib import Path


os.environ["USE_TF"] = "0"
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/v4"
DATA = ROOT / "artifacts/v3/input"


def message(r, i):
    text = r["messages"][i]["text"]
    seller = next((m["text"] for m in reversed(r["messages"][:i]) if m["side"]), "")

    def mask(x):
        return re.sub(r"\d+(?:[., ]\d+)*", " N ", x.lower())

    return "query: " + mask(text)[:165] + " | " + mask(seller)[-72:]


def main():
    model_path = "intfloat/multilingual-e5-small"
    texts = {}
    idx = []
    for name in ("train", "val", "test"):
        for row in json.loads((DATA / f"{name}.json").read_text()):
            for i, _, _ in row["spans"]:
                idx.append(texts.setdefault(message(row, i), len(texts)))
    sig = hashlib.sha256(json.dumps(list(texts)).encode()).hexdigest()
    target = OUT / f"e5_{sig[:12]}.npy"
    OUT.mkdir(exist_ok=True, parents=True)
    print("Unique texts", len(texts), flush=True)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_path)
    enc = AutoModel.from_pretrained(model_path).eval()
    x = (
        np.load(target, mmap_mode="r+")
        if target.exists()
        else np.lib.format.open_memmap(
            target, mode="w+", dtype="float32", shape=(len(texts), enc.config.hidden_size)
        )
    )
    seq = sorted((s for s in texts if not x[texts[s]].any()), key=len)
    start = time.monotonic()
    with torch.inference_mode():
        for a in range(0, len(seq), 48):
            batch = seq[a : a + 48]
            z = tok(batch, truncation=True, max_length=48, padding=True, return_tensors="pt")
            h = enc(**z).last_hidden_state
            pooled = torch.nn.functional.normalize((h * z["attention_mask"][:, :, None]).sum(1))
            x[[texts[s] for s in batch]] = pooled.numpy()
            if a % 960 == 0:
                x.flush()
                print(a, len(seq), round(time.monotonic() - start, 1), flush=True)
    if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=0.001):
        raise ValueError("Bad embeddings")
    np.savez(OUT / "e5.npz", vec=x, idx=idx, sig=(DATA / "signature.txt").read_text())
    print("Finished", flush=True)


if __name__ == "__main__":
    main()
