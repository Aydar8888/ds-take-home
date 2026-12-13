"""Обучение на train и подбор порогов по фолдам val."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from experiments import solution as s


def decisions(validation: s.Dataset, target: s.Dataset, val_scores: list[np.ndarray], target_scores: list[np.ndarray], fit: np.ndarray) -> list[str]:
    combined = np.average(val_scores, axis=0, weights=weights(len(val_scores)))
    other = np.average(target_scores, axis=0, weights=weights(len(target_scores)))
    val_entries = s.confidence_features(validation, combined, val_scores, s.VERTICALS)
    entries = s.confidence_features(target, other, target_scores, s.VERTICALS)
    estimate = s.fit_confidence(val_entries, validation.chats, fit)
    thresholds = s.expected_cutoffs(validation.chats, val_entries, estimate(val_entries),
                                    fit, s.VERTICALS)
    spans, available, *_ = entries
    return [span if active and prob >= thresholds[chat.vertical] else s.NONE
            for chat, span, active, prob in zip(target.chats, spans, available,
                                                estimate(entries), strict=True)]


def weights(count: int) -> list[float]:
    return [1.] if count == 1 else [.75, .25]


def evaluate(val: s.Dataset, scores: list[np.ndarray], label: str="Cross-fitted validation") -> np.ndarray:
    strata = [c.vertical + str(c.target != s.NONE) for c in val.chats]
    result = np.full(len(strata), s.NONE, dtype=object)
    for fit, hold in StratifiedKFold(5, shuffle=True, random_state=s.SEED).split(strata, strata):
        preds = decisions(val, val, scores, scores, fit)
        result[hold] = np.asarray(preds)[hold]
    s.print_scores(label, s.f1(val.chats, result))
    for vertical in s.VERTICALS:
        pairs = [(c.target, p) for c, p in zip(val.chats, result) if c.vertical == vertical]
        print(vertical, "exact / extra / missed / wrong span:",
              sum(t == p != s.NONE for t, p in pairs),
              sum(t == s.NONE != p for t, p in pairs),
              sum(t != s.NONE == p for t, p in pairs),
              sum(t != p and s.NONE not in (t, p) for t, p in pairs))


    return result

def load_scores(path: Path, val: s.Dataset, test: s.Dataset) -> list[np.ndarray]:
    with np.load(path) as cache:
        scores = [cache["val"], cache["test"]]
    for split, dataset, values in zip(("val", "test"), (val, test), scores, strict=True):
        if values.shape != (len(dataset.spans),) or not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid {split} logits for the current candidates")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees-only", action="store_true")
    parser.add_argument("--encoder", help="Local rubert-tiny2 checkpoint or Hugging Face model ID")
    parser.add_argument("--tree-scores", type=Path, help="Reuse tree logits for the same data and candidates")
    neural_cache = parser.add_mutually_exclusive_group()
    neural_cache.add_argument("--neural-scores", type=Path, help="Reuse RuBERT logits for the same data and candidates")
    neural_cache.add_argument("--save-neural-scores", type=Path, help="Save trained RuBERT logits as an .npz file")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()
    if args.trees_only and (args.neural_scores or args.save_neural_scores or args.encoder):
        parser.error("--trees-only cannot be used with RuBERT options")
    train, val, test = s.load_datasets(args.data)
    if args.tree_scores:
        val_tree, test_tree = load_scores(args.tree_scores, val, test)
    else:
        val_tree, test_tree = s.fit_trees(train, [val, test], 6)
    val_scores, test_scores = [val_tree], [test_tree]
    validation = evaluate(val, val_scores, "CatBoost")
    if not args.trees_only:
        if args.neural_scores:
            val_nn, test_nn = load_scores(args.neural_scores, val, test)
        else:
            from experiments import neural

            if args.encoder:
                neural.MODEL = args.encoder
            val_nn, test_nn = neural.fit_neural(train, [val, test], args.device)
            if args.save_neural_scores:
                args.save_neural_scores.parent.mkdir(parents=True, exist_ok=True)
                with args.save_neural_scores.open("wb") as cache:
                    np.savez(cache, val=val_nn, test=test_nn)
        evaluate(val, [val_nn], "RuBERT")
        val_scores.append(val_nn)
        test_scores.append(test_nn)
        validation = evaluate(val, val_scores, "CatBoost + RuBERT (75/25)")
    result = decisions(val, test, val_scores, test_scores, np.arange(len(val.chats)))
    s.write_answer(args.output, test, result)
    s.write_answer(args.output.with_name(args.output.stem + "_val.csv"), val, validation)


if __name__ == "__main__":
    main()
