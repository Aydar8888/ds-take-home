import hashlib
import json

import numpy as np

SPLITS = ("train", "val", "test")


def load(path):
    data = []
    digest = hashlib.sha256()
    for split in SPLITS:
        for ext in ("json", "npz"):
            digest.update((path / f"{split}.{ext}").read_bytes())
        rows = json.loads((path / f"{split}.json").read_text())
        with np.load(path / f"{split}.npz") as f:
            x, y = f["x"], f["y"]
        bounds = np.cumsum([0] + [len(r["spans"]) for r in rows])
        if len(x) != len(y) or len(x) != bounds[-1] or not np.isfinite(x).all():
            raise ValueError(split)
        data.append((rows, x, y, bounds))
    sig = digest.hexdigest()
    if sig != (path / "signature.txt").read_text().strip():
        raise ValueError("Rebuild input. Dataset fingerprint mismatch")
    return data, sig


def save(path, signature, val, test, **kwargs):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, signature=signature, val=val, test=test, **kwargs)
    temp.replace(path)
