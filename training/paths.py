"""Пути к локальным данным и результатам обучения."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
OUT = ROOT / "artifacts"
if os.getenv("AVITO_CPU") == "1":
    OUT = OUT / "cpu"
V3 = OUT / "v3"
WORK = OUT / "training"
V8 = WORK / "v8_results"
