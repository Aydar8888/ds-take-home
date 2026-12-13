from pathlib import Path
"""Проверка прогноза и расчёт качества."""
import json
import argparse
from src.metrics import validate_submission, load_csv_strict, compute_macro_f1

def evaluate(path: str | Path, split: str) -> dict[str, object]:
    raw=f'data/raw/{split}.csv'
    summary=validate_submission(path,raw)
    data=load_csv_strict(raw)
    pred=load_csv_strict(path)
    answers=pred.set_index('chat_id').target_price
    invalid=0
    for row in data.itertuples():
        t=answers[row.chat_id]
        if t!='NONE' and not any(not m['side'] and t in m['text'] for m in json.loads(row.payload)):
            invalid+=1
    if invalid:raise ValueError(f'Ответов вне реплик покупателя: {invalid}')
    return compute_macro_f1(data,pred) if split=='val' else summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    p.add_argument('file')
    a=p.parse_args()
    print(json.dumps(evaluate(a.file,a.split),indent=2,default=str))
