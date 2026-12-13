"""Подготовка локальных данных для отдельных экспериментов V9 и V10."""

import argparse
import json
import subprocess
import sys

from price.evaluation import evaluate
from price.schema import fragment
from .assemble import predictions, read
from .paths import DATA, OUT, ROOT, V3, WORK


def prepare() -> dict:
    """Построить варианты по кандидатам V3, используя V6 для сравнения."""
    data = {}
    for split in ("train", "val", "test"):
        rows = json.loads((V3 / f"input/{split}.json").read_text())
        raw = read(DATA / f"{split}.csv")
        gold = {r["chat_id"]: r.get("target", "NONE") for r in raw}
        base = {}
        if split != "train":
            base = predictions(WORK / ("answer.csv" if split == "test" else "base.csv"))
            data[split + "_base"] = base
        if split == "val":
            scores = evaluate(raw, [base[r["chat_id"]] for r in raw])
            data["val_other"] = {k: {"f1": scores[k]} for k in ("Goods", "Realty", "Transport")}
        samples = []
        for row in rows:
            if row["category"] != "Services":
                continue
            key = row["id"]
            positions = {}
            for span in row["spans"]:
                positions[fragment(row["messages"], span)] = span
            current = base.get(key, "NONE")
            options = sorted(positions, key=lambda value: value != current)[:7]
            if split == "train" and (not options or gold[key] not in ["NONE", *options]):
                continue
            samples.append({
                "cat": row["category"], "id": key, "messages": row["messages"],
                "pos": [positions[value] for value in options], "options": options,
                "focus": 0, "gold": gold[key], "base": current,
            })
        data[split] = samples
    return data


def main() -> None:
    """Запустить выбранную версию LoRA в отдельном каталоге."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["9", "10"])
    version = "v" + parser.parse_args().version
    directory = OUT / version
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "data.json").write_text(json.dumps(prepare(), ensure_ascii=False))
    subprocess.run([sys.executable, ROOT / "training" / version / "train.py"], cwd=directory, check=True)


if __name__ == "__main__":
    main()
