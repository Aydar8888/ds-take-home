"""Обучение RuModernBERT и подбор порогов по пяти фолдам."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data_utils import (
    align_target_to_tokens,
    format_dialogue_with_map,
    precompute_token_msg_ids,
)
from src.metrics import (
    NONE_LABEL,
)
from src.model import ModernBertPriceExtractor, decode_best_span


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DialogueDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


class BucketBatchSampler(Sampler[list[int]]):
    """Сгруппировать примеры по длине, чтобы сократить дополнение последовательностей."""

    def __init__(
        self, lengths: list[int], batch_size: int, shuffle: bool = True, seed: int = 42
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        n = len(self.lengths)
        if not self.shuffle:
            indices = sorted(range(n), key=lambda i: self.lengths[i])
            for i in range(0, n, self.batch_size):
                yield indices[i : i + self.batch_size]
            return

        rng = random.Random(self.seed + self.epoch)
        indices = list(range(n))
        rng.shuffle(indices)
        megabatch_size = self.batch_size * 32
        batches: list[list[int]] = []
        for start in range(0, n, megabatch_size):
            chunk = indices[start : start + megabatch_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8

    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item["input_ids"]
        l = len(seq)
        input_ids[i, :l] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :l] = 1

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "indices": [x["idx"] for x in batch],
    }
    if "start_pos" in batch[0]:
        out["start_pos"] = torch.tensor(
            [x["start_pos"] for x in batch], dtype=torch.long
        )
        out["end_pos"] = torch.tensor([x["end_pos"] for x in batch], dtype=torch.long)
        out["has_price"] = torch.tensor(
            [x["has_price"] for x in batch], dtype=torch.float32
        )
        out["valid_mask"] = torch.tensor(
            [x["valid_mask"] for x in batch], dtype=torch.float32
        )
        out["sample_weight"] = torch.tensor(
            [x.get("sample_weight", 1.0) for x in batch], dtype=torch.float32
        )
    return out


def prepare_records(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    with_targets: bool = True,
) -> list[dict[str, Any]]:
    formatted_list: list[dict[str, Any]] = []
    texts: list[str] = []
    for vertical, payload_json in zip(df["vertical"].tolist(), df["payload"].tolist()):
        fmt = format_dialogue_with_map(payload_json, vertical)
        formatted_list.append(fmt)
        texts.append(fmt["model_text"])

    encs = tokenizer(
        texts,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )

    records: list[dict[str, Any]] = []
    unaligned_count = 0
    for idx in range(len(df)):
        row = df.iloc[idx]
        fmt = formatted_list[idx]
        input_ids = encs["input_ids"][idx]
        offsets = encs["offset_mapping"][idx]
        msg_ids = precompute_token_msg_ids(fmt, offsets)

        rec: dict[str, Any] = {
            "idx": idx,
            "chat_id": row["chat_id"],
            "vertical": row["vertical"],
            "input_ids": input_ids,
            "offsets": offsets,
            "formatted": fmt,
            "token_msg_ids": msg_ids,
        }
        if "fold" in df.columns:
            rec["fold"] = int(row["fold"])

        if with_targets:
            target = row["target"]
            rec["target"] = target
            if target == NONE_LABEL:
                rec["start_pos"] = 0
                rec["end_pos"] = 0
                rec["has_price"] = 0.0
                rec["valid_mask"] = 1.0
            else:
                span = align_target_to_tokens(fmt, target, offsets)
                if span is None:
                    unaligned_count += 1
                    rec["start_pos"] = -100
                    rec["end_pos"] = -100
                    rec["has_price"] = 1.0
                    rec["valid_mask"] = 0.0
                else:
                    rec["start_pos"] = span[0]
                    rec["end_pos"] = span[1]
                    rec["has_price"] = 1.0
                    rec["valid_mask"] = 1.0

        records.append(rec)

    if with_targets:
        print(
            f"Prepared {len(records)} records (unaligned/truncated positives masked: {unaligned_count})"
        )
    return records


@torch.no_grad()
def predict_logits_for_records(
    model: ModernBertPriceExtractor,
    records: list[dict[str, Any]],
    pad_token_id: int,
    eval_batch_size: int,
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Получить прогнозы и вернуть исходный порядок записей."""
    model.eval()
    n = len(records)
    id_to_pos = {r["idx"]: i for i, r in enumerate(records)}
    lengths = [len(r["input_ids"]) for r in records]
    ds = DialogueDataset(records)
    sampler = BucketBatchSampler(lengths, batch_size=eval_batch_size, shuffle=False)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=lambda b: collate_batch(b, pad_token_id),
    )

    start_list: list[np.ndarray | None] = [None] * n
    end_list: list[np.ndarray | None] = [None] * n
    cls_arr = np.zeros(n, dtype=np.float32)

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(
            "cuda", dtype=amp_dtype(), enabled=device.type == "cuda"
        ):
            s_log, e_log, c_log = model(input_ids, attention_mask)

        s_np = s_log.float().cpu().numpy()
        e_np = e_log.float().cpu().numpy()
        c_np = c_log.float().cpu().numpy()
        for b_i, rec_idx in enumerate(batch["indices"]):
            pos = id_to_pos[rec_idx]
            seq_l = len(records[pos]["input_ids"])
            start_list[pos] = s_np[b_i, :seq_l]
            end_list[pos] = e_np[b_i, :seq_l]
            cls_arr[pos] = float(c_np[b_i])

    return start_list, end_list, cls_arr  # type: ignore[return-value]


def decode_records_to_df(
    records: list[dict[str, Any]],
    start_list: list[np.ndarray],
    end_list: list[np.ndarray],
    cls_arr: np.ndarray,
    thresholds: dict[str, float] | None = None,
    max_span_tokens: int = 16,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        dec = decode_best_span(
            start_list[i],
            end_list[i],
            float(cls_arr[i]),
            rec["formatted"],
            rec["offsets"],
            rec["token_msg_ids"],
            max_span_tokens=max_span_tokens,
        )
        vert = rec["vertical"]
        tau = 0.0 if thresholds is None else float(thresholds.get(vert, 0.0))
        pred_price = (
            dec["pred_span"]
            if (dec["pred_span"] != NONE_LABEL and dec["score"] > tau)
            else NONE_LABEL
        )
        row: dict[str, Any] = {
            "chat_id": rec["chat_id"],
            "vertical": vert,
            "pred_span": dec["pred_span"],
            "target_price": pred_price,
            "qa_margin": dec["qa_margin"],
            "cls_logit": dec["cls_logit"],
            "score": dec["score"],
            "p_has_price": dec["p_has_price"],
        }
        if "target" in rec:
            row["target"] = rec["target"]
        if "fold" in rec:
            row["fold"] = rec["fold"]
        rows.append(row)
    return pd.DataFrame(rows)


def amp_dtype():
    return (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
