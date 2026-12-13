"""Обучение из трёх исходных CSV без чтения сохранённых ответов или assets."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from training.paths import DATA, OUT, ROOT, V3, V8, WORK


def launch(script: str, *args: str | Path, cwd: Path = ROOT) -> None:
    """Выполнить один скрипт и прервать обучение при ошибке."""
    print(f"Запуск {script}", *args, flush=True)
    subprocess.run([sys.executable, "-u", ROOT / script, *args], cwd=cwd, check=True)


def foundation() -> None:
    """Обучить деревья и RuBERT-tiny2, откалибровать выбор NONE."""
    folder = OUT / "foundation"
    run = folder / "fit"
    folder.mkdir(exist_ok=True)
    tiny = OUT / "rubert.npz"
    if not tiny.exists():
        launch("experiments/automatic/train_bert.py", "cuda")
    if not (run / "ready.json").exists():
        launch("cascade/restore.py", "--out", run, "--neural-scores", tiny)
    cache = folder / "artifacts"
    cache.mkdir(exist_ok=True)
    shutil.copy2(tiny, cache / "rubert.npz")
    shutil.copy2(run / "tree.npz", cache / "tree.npz")
    (folder / "latest.txt").write_text(run.name)
    launch("cascade/intent.py", "--project", folder)
    launch("cascade/rank_local.py", "--project", folder)


def encoders() -> None:
    """Обучить классификатор наличия цены и два больших энкодера."""
    launch("cascade/v3/local.py")
    for model in ("rubase", "xlmr"):
        launch("cascade/v3/gpu.py", "--input", V3 / "input", "--out", V3 / "colab",
               "--model", model, "--seed", "723")
    launch("cascade/v3/repeat.py")


def verification() -> None:
    """Обучить модели по фолдам и выполнить проверку ответов через QA."""
    for name in ("embed", "fit", "meta", "hybrid"):
        launch(f"cascade/v4/{name}.py")
    launch("cascade/qa/qa.py", "--out", OUT / "referee")
    launch("cascade/qa/referee.py")
    launch("cascade/qa/veto.py")


def reranking() -> None:
    """Обучить одиночный RuModernBERT и пять моделей на групповых фолдах."""
    from training.assemble import assemble
    from training.auxiliary import build

    assemble(first=True)
    build()
    shutil.copytree(V3 / "input", WORK / "input", dirs_exist_ok=True)
    shutil.copy2(DATA / "val.csv", WORK / "val.csv")
    for fold in range(-1, 5):
        import numpy as np

        checkpoint = V8 / f"fold_{fold}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                if bool(saved["complete"]) and not bool(saved["smoke"]):
                    continue
        launch("training/v8/train.py", str(fold), cwd=WORK)
    launch("training/v8/combine.py", cwd=WORK)


def assemble_result() -> None:
    """Собрать прогнозы из новых выходов моделей."""
    from training.assemble import assemble

    assemble()
    shutil.copyfile(OUT / "answer.csv", ROOT / "answer.csv")


def prepare() -> None:
    """Записать позиции и признаки всех кандидатов."""
    launch("cascade/v3/prepare.py")


def neighbors() -> None:
    """Рассчитать индексы соседей на текущем train."""
    from training.neighbors import build

    build()


STAGES = {
    "prepare": prepare, "neighbors": neighbors, "foundation": foundation,
    "encoders": encoders, "verification": verification, "reranking": reranking,
    "assemble": assemble_result,
}


def main() -> None:
    """Проверить входы и выполнить весь цикл или выбранный этап."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Обучить отдельную версию без GPU")
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--resume", action="store_true", help="Продолжить прерванный запуск")
    args = parser.parse_args()
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    missing = [name for name in ("train.csv", "val.csv", "test.csv") if not (DATA / name).is_file()]
    if missing:
        parser.error(f"Добавьте в {DATA} файлы {', '.join(missing)}")
    if args.cpu:
        if args.stage or args.resume:
            parser.error("--cpu запускает отдельный полный цикл")
        os.environ["AVITO_CPU"] = "1"
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        launch("cascade/v3/prepare.py")
        for module in ("training.neighbors", "training.cpu"):
            subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
        return
    if args.stage in (None, "foundation", "encoders", "verification", "reranking"):
        try:
            import torch
        except ImportError:
            parser.error("Установите PyTorch с поддержкой CUDA и зависимости из requirements-train.txt")
        if not torch.cuda.is_available():
            parser.error("Для обучения нейросетей требуется GPU с CUDA. См. TRAINING.md")
    digest = hashlib.sha256()
    for split in ("train", "val", "test"):
        digest.update((DATA / f"{split}.csv").read_bytes())
    marker = OUT / "inputs.sha256"
    if marker.exists() and marker.read_text() != digest.hexdigest():
        raise SystemExit("Изменились данные. Перенесите artifacts в отдельную папку.")
    if not args.stage and not args.resume and OUT.exists() and any(p.name != "cpu" for p in OUT.iterdir()):
        raise SystemExit("Для чистого запуска перенесите artifacts или укажите --resume.")
    OUT.mkdir(exist_ok=True)
    marker.write_text(digest.hexdigest())
    for name, action in STAGES.items():
        if args.stage and args.stage != name:
            continue
        done = OUT / f"{name}.done"
        if args.resume and done.exists():
            continue
        print(f"Этап {list(STAGES).index(name) + 1} из {len(STAGES)} — {name}", flush=True)
        action()
        done.touch()
        if name == "assemble":
            print("Файл с прогнозами", ROOT / "answer.csv")


if __name__ == "__main__":
    main()
