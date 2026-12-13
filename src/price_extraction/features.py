"""Текстовые признаки кандидатов на цену."""

import re
from collections.abc import Callable, Sequence
from math import log1p

import pandas as pd

from price_extraction.candidates import Message, PriceCandidate, find_price_candidates

_DIGIT = re.compile(r"\d")
_OFFER = re.compile(r"\b(?:предлагаю|дам|готова?|возьму|заберу|куплю|могу)\b", re.IGNORECASE)
_SELLER_ACCEPTS = re.compile(
    r"\b(?:да|хорошо|договорились|соглас(?:ен|на|ны)|устраивает|подойд[её]т)\b",
    re.IGNORECASE,
)
_SELLER_REFUSES = re.compile(
    r"\b(?:нет|без\s+торга|не\s+(?:соглас(?:ен|на|ны)|устраивает|подойд[её]т|продам|отдам|готов[аы]?))\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"(?<!\d)[.,]|[.,](?!\d)|[;!?\n]")
_REJECTED_PRICE = re.compile(
    r"\b(?:не\s+(?:готов[аы]?|куплю|возьму|заберу|устраивает|потяну|смогу)|дорого)\b",
    re.IGNORECASE,
)
_CORRECTED_PRICE = re.compile(
    r"\b(?:ошиб(?:ся|лась|лись)|опечатк[ау]|имел[аи]?\s+в\s+виду|точнее|поправк[ау])\b",
    re.IGNORECASE,
)
_BUDGET = re.compile(
    r"\b(?:потолок|край|максимум|бюджет|не\s+(?:дороже|больше|выше)|готов[аы]?)\b",
    re.IGNORECASE,
)
_SHORT_PRICE = re.compile(r"\s*(?:за|до)?\s*", re.IGNORECASE)


def _marked_context(
    messages: Sequence[Message], candidate: PriceCandidate, vertical: str, context_chars: int
) -> str:
    text = messages[candidate.message_index]["text"]
    left = text[max(0, candidate.start - context_chars) : candidate.start]
    right = text[candidate.end : candidate.end + context_chars]
    context = f"vertical_{vertical} {left} price_start {candidate.text} price_end {right}"
    return _DIGIT.sub("0", context)


def _seller_responses(messages: Sequence[Message]) -> dict[int, str]:
    responses = {}
    next_response = "absent"
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message["side"] is False:
            responses[index] = next_response
        elif _SELLER_REFUSES.search(message["text"]):
            next_response = "refusal_marker"
        elif _SELLER_ACCEPTS.search(message["text"]):
            next_response = "agreement_marker"
        else:
            next_response = "no_marker"
    return responses


def _dialogue_features(
    messages: Sequence[Message], candidates: Sequence[PriceCandidate], vertical: str
) -> list[dict[str, float | str]]:
    positions = sorted({(candidate.message_index, candidate.start) for candidate in candidates})
    rank_by_position = {position: rank for rank, position in enumerate(positions)}
    buyer_positions = [index for index, message in enumerate(messages) if message["side"] is False]
    buyer_rank_from_end = {index: rank for rank, index in enumerate(reversed(buyer_positions))}
    responses = _seller_responses(messages)
    position_count = len(positions)
    position_group = str(position_count) if position_count < 3 else "3+"
    features = []
    for candidate in candidates:
        index = candidate.message_index
        text = messages[index]["text"]
        left = text[max(0, candidate.start - 30) : candidate.start]
        response = responses[index]
        features.append(
            {
                "log_dialogue_size": log1p(len(messages)),
                "log_candidate_positions": log1p(position_count),
                "candidate_position": rank_by_position[index, candidate.start]
                / max(1, position_count - 1),
                "log_buyer_messages_after": log1p(buyer_rank_from_end[index]),
                "log_span_length": log1p(len(candidate.text)),
                "offer_marker": float(bool(_OFFER.search(left))),
                "question_mark": float("?" in text),
                "seller_response": response,
                "vertical_and_response": f"{vertical}_{response}",
                "vertical_and_candidate_count": f"{vertical}_{position_group}",
            }
        )
    return features


def _mention_type(text: str, start: int, end: int) -> str:
    left = _CLAUSE_BREAK.split(text[max(0, start - 40) : start])[-1]
    right = _CLAUSE_BREAK.split(text[end : end + 40])[0]
    context = f"{left} {right}"
    if _REJECTED_PRICE.search(context):
        return "rejected"
    if _CORRECTED_PRICE.search(context):
        return "correction"
    if _BUDGET.search(context) or _OFFER.search(context):
        return "offer"
    if _SHORT_PRICE.fullmatch(left) and not text[end:].strip(" \t\n?.!,):"):
        return "short_amount"
    return "other"


def negotiation_features(
    messages: Sequence[Message], candidates: Sequence[PriceCandidate], vertical: str
) -> list[dict[str, float | str]]:
    """Отметить роль упоминания и порядок сообщений с возможными предложениями."""
    mention_types = [
        _mention_type(messages[candidate.message_index]["text"], candidate.start, candidate.end)
        for candidate in candidates
    ]
    offer_messages = sorted(
        {
            candidate.message_index
            for candidate, mention in zip(candidates, mention_types, strict=True)
            if mention in {"offer", "short_amount", "correction"}
        }
    )
    features = []
    for candidate, mention in zip(candidates, mention_types, strict=True):
        before = sum(index < candidate.message_index for index in offer_messages)
        after = sum(index > candidate.message_index for index in offer_messages)
        sequence_role = "followed" if after else "latest" if before else "single"
        features.append(
            {
                "mention_type": mention,
                "log_earlier_offer_messages": log1p(before),
                "log_later_offer_messages": log1p(after),
                "mention_and_sequence": f"{mention}_{sequence_role}",
                "vertical_and_sequence": f"{vertical}_{sequence_role}",
            }
        )
    return features


def build_candidate_features(
    dialogues: pd.DataFrame,
    *,
    context_chars: int = 80,
    candidate_generator: Callable[
        [Sequence[Message]], list[PriceCandidate]
    ] = find_price_candidates,
    include_dialogue_features: bool = False,
    include_previous_seller: bool = False,
    include_tree_features: bool = False,
    extra_feature_builder: Callable[
        [Sequence[Message], Sequence[PriceCandidate], str], list[dict[str, float | str]]
    ]
    | None = None,
) -> pd.DataFrame:
    """Собрать признаки и сохранить оригинальные строки кандидатов для ответа."""
    feature_builder = extra_feature_builder or (
        _dialogue_features if include_dialogue_features else None
    )
    rows = []
    dialogue_features = []
    tree_features = []
    for row in dialogues.itertuples():
        candidates = candidate_generator(row.payload)
        seller_contexts = {}
        if include_previous_seller:
            previous_seller = None
            for index, message in enumerate(row.payload):
                if message["side"] is True:
                    previous_seller = (
                        _DIGIT.sub("0", message["text"][-context_chars:]) if context_chars else ""
                    )
                elif previous_seller:
                    seller_contexts[index] = f" seller_previous {previous_seller}"
        rows.extend(
            (
                row.Index,
                candidate.text,
                _marked_context(row.payload, candidate, row.vertical, context_chars)
                + seller_contexts.get(candidate.message_index, ""),
                candidate.message_index,
                candidate.start,
                candidate.end,
            )
            for candidate in candidates
        )
        if feature_builder is not None and candidates:
            dialogue_features.extend(feature_builder(row.payload, candidates, row.vertical))

        if include_tree_features and candidates:
            tree_features.extend(candidate_tree_features(row.payload, candidates, row.vertical))

    frame = pd.DataFrame(
        rows,
        columns=["dialogue_index", "candidate_text", "context", "message_index", "start", "end"],
    )
    if feature_builder is not None:
        frame["dialogue_features"] = dialogue_features
    if include_tree_features:
        frame["tree_features"] = tree_features
    return frame


_SELLER_PRICE_TOPIC = re.compile(
    r"\b(?:цен\w*|стоимост\w*|сумм\w*|бюджет\w*|торг\w*|за\s+сколько)\b",
    re.IGNORECASE,
)
_SELLER_SCHEDULE_TOPIC = re.compile(
    r"\b(?:запис\w*|дат[ауые]|день|врем[яени]+|во\s+сколько|когда|окошк\w*)\b",
    re.IGNORECASE,
)


def negotiation_with_seller_cues(
    messages: Sequence[Message], candidates: Sequence[PriceCandidate], vertical: str
) -> list[dict[str, float | str]]:
    """Добавить признаки темы ближайшей предыдущей реплики продавца."""
    features = negotiation_features(messages, candidates, vertical)
    previous_cues = {}
    cues = {}
    for index, message in enumerate(messages):
        if message["side"] is True:
            seller_text = message["text"]
            cues = {
                "seller_price_topic": float(bool(_SELLER_PRICE_TOPIC.search(seller_text))),
                "seller_schedule_topic": float(bool(_SELLER_SCHEDULE_TOPIC.search(seller_text))),
                "seller_question": float("?" in seller_text),
            }
        else:
            previous_cues[index] = cues

    for candidate, row in zip(candidates, features, strict=True):
        row.update(previous_cues.get(candidate.message_index, {}))
    return features


_AMOUNT_NUMBER = re.compile(r"\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?")
_MILLION_UNIT = re.compile(r"\s*(?:млн|миллион|лям|кк)", re.IGNORECASE)
_THOUSAND_UNIT = re.compile(r"\s*(?:тыс|тыщ|[кт](?![а-яёa-z]))", re.IGNORECASE)


def _structured_amount(span: str) -> float:
    """Получить числовой признак из исходного ценового фрагмента."""
    match = _AMOUNT_NUMBER.search(span)
    if match is None:
        return 0.0
    number = float(re.sub(r"\s", "", match.group()).replace(",", "."))
    suffix = span[match.end() :]
    if _MILLION_UNIT.match(suffix):
        return number * 1_000_000
    if _THOUSAND_UNIT.match(suffix):
        return number * 1_000
    return number


def candidate_tree_features(
    messages: Sequence[Message], candidates: Sequence[PriceCandidate], vertical: str
) -> list[dict[str, float | str]]:
    """Признаки суммы и её сопоставления с другими упоминаниями в диалоге."""
    features = _dialogue_features(messages, candidates, vertical)
    amounts = [_structured_amount(candidate.text) for candidate in candidates]
    for candidate, amount, row in zip(candidates, amounts, features, strict=True):
        alternatives = [
            other_amount
            for other, other_amount in zip(candidates, amounts, strict=True)
            if other_amount > 0
            and (
                other.message_index != candidate.message_index
                or other.end <= candidate.start
                or other.start >= candidate.end
            )
        ]
        largest = max(alternatives, default=0.0)
        row.update(
            {
                "log_amount": log1p(amount),
                "log_amount_gap": log1p(amount) - log1p(largest),
                "larger_alternatives": float(sum(other > amount for other in alternatives)),
                "ends_message": float(
                    not messages[candidate.message_index]["text"][candidate.end :].strip(" .!?")
                ),
                "vertical": vertical,
            }
        )
    return features
