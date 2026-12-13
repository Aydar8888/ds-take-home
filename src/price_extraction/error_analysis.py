"""Сопоставление неверного первого кандидата с эталоном."""

import pandas as pd


def ranking_error_pairs(
    dialogues: pd.DataFrame, ranked: pd.DataFrame, candidates: pd.DataFrame
) -> pd.DataFrame:
    """Найти диалоги, в которых эталон есть среди кандидатов, но выбран другой."""
    expected = candidates["dialogue_index"].map(dialogues["target"])
    references = candidates.loc[
        expected.ne("NONE") & candidates["candidate_text"].eq(expected)
    ].groupby("dialogue_index", sort=True)

    rows = []
    for index, matches in references:
        top = ranked.loc[index]
        target = dialogues.at[index, "target"]
        if top["candidate_text"] == target:
            continue

        same_message = matches["message_index"].eq(top["message_index"])
        overlap = same_message & matches["start"].lt(top["end"]) & matches["end"].gt(top["start"])
        if overlap.any():
            reference = matches.loc[overlap].iloc[0]
            relation = "Пересекаются"
        elif same_message.any():
            reference = matches.loc[same_message].iloc[0]
            relation = "Одна реплика без пересечения"
        else:
            reference = matches.iloc[0]
            relation = "Разные реплики"

        rows.append(
            {
                "dialogue_index": index,
                "vertical": dialogues.at[index, "vertical"],
                "candidate_text": top["candidate_text"],
                "target": target,
                "relation": relation,
                "candidate_message": int(top["message_index"]),
                "target_message": int(reference["message_index"]),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "dialogue_index",
            "vertical",
            "candidate_text",
            "target",
            "relation",
            "candidate_message",
            "target_message",
        ],
    ).set_index("dialogue_index")
