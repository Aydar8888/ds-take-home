"""Калибровка базового ансамбля и подготовка признаков Services."""
import argparse
import json
import sys
import re
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from data import read, write, NONE
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"automatic"))
import solution as s
from predict import weights


def export(out, name, data, val, target, vs, ts):
    mix = lambda scores: np.average(scores, axis=0, weights=weights(len(scores)))
    combined = mix(ts)
    features = s.confidence_features(val,mix(vs),vs,s.VERTICALS)
    entries = s.confidence_features(target,combined,ts,s.VERTICALS)
    strata = [c.vertical+str(c.target!=NONE) for c in val.chats]
    splits = (StratifiedKFold(5,shuffle=True,random_state=s.SEED).split(strata,strata)
              if name=="val" else [(np.arange(len(strata)),np.arange(len(target.chats)))])
    prob = np.zeros(len(target.chats))
    limit = np.zeros_like(prob)
    for fit,hold in splits:
        estimate = s.fit_confidence(features,val.chats,fit)
        cut = s.expected_cutoffs(val.chats,features,estimate(features),fit,s.VERTICALS)
        prob[hold] = estimate(entries)[hold]
        limit[hold] = [cut[target.chats[i].vertical] for i in hold]
    records, answers, errors = [], [], []
    for i,c in enumerate(target.chats):
        a,b = target.offsets[i:i+2]
        opts = {NONE:[]}
        keys = {}
        for j in range(a,b):
            sp = target.spans[j]
            opts.setdefault(sp.text,[]).append([sp.message,sp.start,sp.end])
            keys.setdefault(sp.text,[]).append(j)
        top = entries[0][i]
        answer = top if prob[i]>=limit[i] else NONE
        answers.append(answer)
        raw = np.asarray([[0.]*len(ts)]+[[float(z[idx].max()) for z in ts] for idx in keys.values()])
        p = np.array([1.])
        if keys:
            logits = np.array([combined[idx].max() for idx in keys.values()])
            p = np.r_[1-prob[i],prob[i]*softmax(logits)]

        if c.vertical=="Services":
            old=len(opts)
            for j,m in enumerate(c.messages):
                if not m["side"]:
                    for match in re.finditer(r"(?i)\b(?:тысяч[аиу]?|тыс\.?|миллион(?:а|ов)?)\s+\d+(?:[.,]\d+)?\b",m["text"]):
                        opts.setdefault(match.group(),[]).append([j,*match.span()])
            if len(opts)>old:
                p=np.pad(p,(0,len(opts)-old))
                raw=np.pad(raw,((0,len(opts)-old),(0,0)))
        risk = 1-abs(prob[i]-limit[i]) if keys else 0.
        records.append(dict(id=c.chat_id,category=c.vertical,options=opts,p=p.tolist(),
                            scores=raw.tolist(),votes=raw.argmax(axis=0).tolist(),
                            winner=list(opts).index(answer),risk=float(risk)))
        if name=="val" and c.vertical=="Services" and answer!=c.target:
            kind = ("extra" if c.target==NONE else "uncovered" if c.target not in keys
                    else "threshold" if top==c.target else "ranking")
            errors.append(dict(id=c.chat_id,kind=kind,target=c.target,answer=answer,top=top,
                               expert_covered=c.target in opts,confidence=prob[i],cutoff=limit[i],messages=c.messages))
    write(out/f"{name}_base.csv",read(data,name),answers)
    (out/f"{name}.json").write_text(json.dumps(records,ensure_ascii=False))
    if name=="val":
        from collections import Counter
        impossible=[dict(id=c.chat_id,category=c.vertical,target=c.target) for c in target.chats
                    if c.target!=NONE and not any(not m["side"] and c.target in m["text"] for m in c.messages)]
        (out/"missing_literal.json").write_text(json.dumps(impossible,ensure_ascii=False,indent=2))
        s.print_scores("OOF",s.f1(target.chats,answers))
        print("Services",Counter(e["kind"] for e in errors))
        ids = {e["id"] for e in errors}
        queue = sorted((r for r in records if r["category"]=="Services" and len(r["options"])>1),
                       key=lambda r:(-r["risk"],r["id"]))
        for n in (10,30,50):
            print("Budget",n,"errors",sum(r["id"] in ids for r in queue[:n]))
        (out/"services_errors.json").write_text(json.dumps(errors,ensure_ascii=False,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("data/raw"))
    parser.add_argument("--out",type=Path,default=Path("artifacts/restored"))
    parser.add_argument("--val-only",action="store_true")
    parser.add_argument("--tree-scores",type=Path)
    parser.add_argument("--neural-scores",type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/"ready.json").exists():
        parser.error("Use a fresh --out to keep previous results separate")
    data = args.data
    val = s.prepare(s.read_chats(data/"val.csv",labeled=True))
    sets = {"val":val}
    if not args.val_only and (data/"test.csv").exists():
        sets["test"]=s.prepare(s.read_chats(data/"test.csv",labeled=False))
    if not args.tree_scores:
        train=s.read_chats(data/"train.csv",labeled=True,training=True)
        blocked={json.dumps(c.messages,sort_keys=True) for c in val.chats}
        train=s.prepare([c for c in train if json.dumps(c.messages,sort_keys=True) not in blocked])
        print("Fitting original trees",flush=True)
        np.savez(out/"tree.npz",**dict(zip(sets,s.fit_trees(train,list(sets.values()),4))))
        args.tree_scores=out/"tree.npz"
    scores={k:[] for k in sets}
    for path in filter(None,[args.tree_scores,args.neural_scores]):
        with np.load(path) as f:
            for k,d in sets.items():
                z=f[k]
                if z.shape!=(len(d.spans),) or not np.isfinite(z).all():
                    raise ValueError(f"Incompatible cache {path} {k}")
                scores[k].append(z)
    for k,d in sets.items():
        export(out,k,data,val,d,scores["val"],scores[k])
    (out/"ready.json").write_text(json.dumps(vars(args),default=str))


if __name__=="__main__":
    main()
