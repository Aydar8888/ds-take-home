"""Сверка исторической отправки по сохранённым оценкам."""

import argparse
import hashlib
from pathlib import Path

from price.pipeline import run, save

EXPECTED = "22ad7156e5fb1d09baaf289f4a3eb58cb390d6850515db94cc459d6685a63b6a"


def main() -> None:
    """Сформировать ответ и сверить его с контрольной суммой отправки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    rows = run(args.data, "test")
    path = Path("reference.csv")
    save(rows, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path} · {len(rows)} строк · SHA-256 {digest}")
    if digest != EXPECTED:
        raise SystemExit("Файл отличается от контрольной отправки")


if __name__ == "__main__":
    main()
