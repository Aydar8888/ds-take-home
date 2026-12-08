"""Check that scripts and notebooks resolve the same checkout."""

from pathlib import Path

from price_extraction.config import ARTIFACTS_DIR, PROJECT_ROOT, RAW_DATA_DIR, SUBMISSIONS_DIR


def test_paths_are_relative_to_project(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    assert PROJECT_ROOT == root
    assert RAW_DATA_DIR == root / "data" / "raw"
    assert ARTIFACTS_DIR == root / "artifacts"
    assert SUBMISSIONS_DIR == root / "submissions"
