"""Обучение небольшого русскоязычного энкодера для оценки кандидатов."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
import os
import random
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiments.candidates import normalize

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MAX_TOKENS = 160
SHAPES = 4096
SEED = 723


@dataclass
class Example:
    tokens: list
    indices: list
    boundaries: list
    shapes: list


def tokenize_dataset(dataset, tokenizer):
    examples = []
    roles = [tokenizer.encode(role, add_special_tokens=False) for role in ("Покупатель:", "Продавец:")]
    for chat_number, chat in enumerate(dataset.chats):
        begin, end = dataset.offsets[chat_number:chat_number + 2]
        if begin == end:
            continue
        texts = [message["text"] or "" for message in chat.messages]
        encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        tokens, locations = [], []
        for message, ids in zip(chat.messages, encoded["input_ids"], strict=True):
            tokens.extend(roles[int(message["side"])])
            locations.append(len(tokens))
            tokens.extend(ids)
            tokens.append(tokenizer.sep_token_id)

        windows = {}
        capacity = MAX_TOKENS - 2
        for index in range(begin, end):
            span = dataset.spans[index]
            offsets = encoded["offset_mapping"][span.message]
            if not offsets:
                continue
            start = bisect_right(offsets, span.start, key=lambda offset: offset[1])
            finish = bisect_left(offsets, span.end, key=lambda offset: offset[0]) - 1
            if start > finish or start >= len(offsets):
                continue
            first = locations[span.message] + start
            last = locations[span.message] + finish

            center = (first + last) // 2
            window_start = (center // 80) * 80 - 40
            window_start = min(max(0, window_start), max(0, len(tokens) - capacity))
            window_start = min(window_start, first)
            window_start = max(window_start, last - capacity + 1)
            if window_start not in windows:
                window = [tokenizer.cls_token_id] + tokens[window_start:window_start + capacity]
                window.append(tokenizer.sep_token_id)
                windows[window_start] = Example(window, [], [], [])
            example = windows[window_start]
            example.indices.append(index)
            example.boundaries.append((first - window_start + 1, last - window_start + 1))
            example.shapes.append(zlib.crc32(normalize(span.text).encode()) % SHAPES)
        examples.extend(windows.values())
    return examples


def batches(examples, batch_size, rng=None):
    order = list(range(len(examples)))
    if rng is not None:
        rng.shuffle(order)
    windows = []
    for offset in range(0, len(order), batch_size * 30):
        block = order[offset:offset + batch_size * 30]
        block.sort(key=lambda i: len(examples[i].tokens))
        windows.extend(block[i:i + batch_size] for i in range(0, len(block), batch_size))
    if rng is not None:
        rng.shuffle(windows)
    for indices in windows:
        yield [examples[i] for i in indices]


def collate(batch, data, features, device):
    width = math.ceil(max(len(row.tokens) for row in batch) / 8) * 8
    tokens = np.zeros((len(batch), width), dtype=np.int64)
    attention = np.zeros_like(tokens, dtype=bool)
    all_indices, all_positions, all_shapes, all_rows = [], [], [], []
    for row_index, row in enumerate(batch):
        tokens[row_index, :len(row.tokens)] = row.tokens
        attention[row_index, :len(row.tokens)] = True
        all_indices.extend(row.indices)
        all_positions.extend(row.boundaries)
        all_shapes.extend(row.shapes)
        all_rows.extend([row_index] * len(row.indices))

    idx = np.array(all_indices)
    inputs = tokens, attention, np.array(all_rows), np.array(all_positions), np.array(all_shapes), features[idx]
    return [torch.from_numpy(item).to(device) for item in inputs], idx, torch.from_numpy(data.labels[idx]).to(device)


class PriceEncoder(nn.Module):
    def __init__(self, feature_size):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            MODEL, revision=REVISION, use_safetensors=True, attn_implementation="sdpa",
            add_pooling_layer=False,
        )
        self.encoder.embeddings.requires_grad_(False)
        self.shape = nn.Embedding(SHAPES, 20)
        hidden = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden * 4 + feature_size + 20),
            nn.Linear(hidden * 4 + feature_size + 20, 192),
            nn.GELU(),
            nn.Dropout(0.13),
            nn.Linear(192, 1),
        )

    def forward(self, tokens, attention, rows, boundaries, shapes, features):
        hidden = self.encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
        start, end = boundaries.unbind(1)
        features = torch.cat((hidden[rows, start], hidden[rows, end],
                              hidden[rows, (start - 1).clamp(min=0)],
                              hidden[rows, (end + 1).clamp(max=hidden.shape[1] - 1)],
                              features, self.shape(shapes)), dim=1)
        return self.classifier(features).squeeze(1)


@torch.inference_mode()
def predict(model, data, examples, features, device):
    model.eval()
    scores = np.full(len(data.spans), -5.0)
    for batch in batches(examples, 64):
        inputs, indices, _ = collate(batch, data, features, device)
        scores[indices] = model(*inputs).cpu().numpy()
    return scores


def fit_neural(train, datasets, requested_device):
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(requested_device)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    print(f"Preparing RuBERT on {device}", flush=True)
    train_examples = tokenize_dataset(train, tokenizer)
    external_examples = [tokenize_dataset(data, tokenizer) for data in datasets]
    mean = train.numeric.mean(axis=0)
    scale = np.maximum(0.1, train.numeric.std(axis=0))
    train_features = np.clip((train.numeric - mean) / scale, -8, 8)
    external_features = [np.clip((data.numeric - mean) / scale, -8, 8) for data in datasets]
    model = PriceEncoder(train_features.shape[1]).to(device)
    enc_params = [param for param in model.encoder.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": 1.4e-4},
        {"params": list(model.shape.parameters()) + list(model.classifier.parameters()), "lr": 7e-4},
    ])
    batch_size = 48
    epochs = 5
    steps = math.ceil(len(train_examples) / batch_size) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, steps // 12),
                                               num_training_steps=steps)
    epoch_weights = {3: 0.25, 4: 0.35, 5: 0.40}
    external_scores = [np.zeros(len(data.spans)) for data in datasets]
    for epoch in range(1, epochs + 1):
        model.train()
        average = torch.zeros((), device=device)
        count = 0
        for batch in batches(train_examples, batch_size, rng):
            inputs, _, labels = collate(batch, train, train_features, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            average += loss.detach()
            count += 1
            if count % 120 == 0:
                print(f"RuBERT epoch {epoch}/{epochs}, batch {count}, loss {average.item() / count:.4f}", flush=True)
        print(f"RuBERT epoch {epoch}/{epochs}, loss {average.item() / count:.4f}", flush=True)
        if epoch in epoch_weights:
            for output, data, examples, features in zip(external_scores, datasets, external_examples, external_features):
                output += epoch_weights[epoch] * predict(model, data, examples, features, device)
    return external_scores
