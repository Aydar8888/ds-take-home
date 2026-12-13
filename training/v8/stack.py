import os, csv, json, zipfile
from pathlib import Path
import numpy as np
from .common import load
from .compare import read, score

out=Path('v8_results')
archive=Path(os.environ.get('V8_BACKUP','V8_results.zip'))

def backup():
    temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.name!='tmp.npz':
                z.write(p,p.name)
    temp.replace(archive)

def summarize(ds,z):
    rows,x,y,b=ds
    features=[]
    keys=[]
    labels=[]
    for i,r in enumerate(rows):
        options={}
        for j,(m,l,h) in enumerate(r['spans'],b[i]):
            text=r['messages'][m]['text'][l:h]
            options.setdefault(text,[]).append(j)
        if not options:
            continue
        scores=np.stack([z[js].max(0) for js in options.values()])
        best=scores.max(0)
        second=np.sort(scores,axis=0)[-2] if len(options)>1 else np.full(3,-10.)
        for (t,js),v in zip(options.items(),scores):
            rival=np.where(v==best,second,best)
            features.append([*v,*(v-rival),*(v==best),len(js),len(options),len(t),*x[js[0],-4:]])
            keys.append((r['id'],t))
            labels.append(y[js[0]])
    return np.asarray(features),keys,np.asarray(labels)

def run(smoke):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data,sig=load(Path('input'))
    aux=np.load('aux.npz')
    owner=np.repeat(aux['folds'],np.diff(data[0][3]))
    train=np.full(len(owner),np.nan)
    models=[]
    for k in range(5):
        with np.load(out/f'fold_{k}.npz') as f:
            assert f['complete'] and bool(f['smoke'])==smoke and str(f['signature'])==sig
            assert np.array_equal(f['idx'],np.flatnonzero(owner==k))
            train[f['idx']]=f['oof']
            models.append([f['val'],f['test']])
    assert np.isfinite(train).all()
    print('OOF candidates',len(train),'missing',sum(train==-100))
    def matrix(ds,split,neural):
        return summarize(ds,np.column_stack([aux[split],np.clip(neural,-15,15)]))
    X,_,y=matrix(data[0],'train',train)
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=500))
    clf.fit(X,y)
    gold=read('val.csv','target')
    report={}
    for j,(split,source) in enumerate([('val','base.csv'),('test','answer.csv')]):
        base=read(source,'target_price')
        ds=data[j+1]
        neural=np.stack([m[j] for m in models])
        X,keys,_=matrix(ds,split,neural.mean(0))
        prob=clf.predict_proba(X)[:,1]
        best={i:(0.,'NONE') for i in base}
        votes={i:[] for i in base}
        for (i,t),p in zip(keys,prob):
            best[i]=max(best[i],(float(p),t))
        for scores in neural:
            for row,a,b in zip(ds[0],ds[3][:-1],ds[3][1:],strict=True):
                t='NONE'
                if b>a and scores[a:b].max()>0:
                    m,l,h=row['spans'][scores[a:b].argmax()]
                    t=row['messages'][m]['text'][l:h]
                votes[row['id']].append(t)
        majority={i:max(dict.fromkeys(v),key=v.count) if max(v.count(t) for t in v)>=3 else 'NONE' for i,v in votes.items()}
        stack={i:t if p>=.45 else 'NONE' for i,(p,t) in best.items()}
        variants={'Контекст':base,'vote':majority,'stack':stack}
        for name in ['rerank','guard']:
            pred=base.copy()
            for i,t in stack.items():
                if t==base[i] or votes[i].count(t)<4:
                    continue
                if name=='rerank' and 'NONE' in (t,base[i]):
                    continue
                if (t=='NONE' and best[i][0]<.1) or (t!='NONE' and best[i][0]>.85):
                    pred[i]=t
            variants[name]=pred
        for name,pred in variants.items():
            diff=[i for i in pred if pred[i]!=base[i]]
            stats={'changes':len(diff)}
            if split=='val':
                stats.update(score(ds[0],pred,gold))
                stats.update(fixed=sum(pred[i]==gold[i] for i in diff),broken=sum(base[i]==gold[i] for i in diff))
            report[split+'_'+name]=stats
            print(split,name,stats)
            if name!='Контекст':
                with (out/f'{split}_{name}.csv').open('w',newline='',encoding='utf8') as stream:
                    w=csv.writer(stream)
                    w.writerow(['chat_id','target_price'])
                    w.writerows(pred.items())
        with (out/f'{split}_audit.csv').open('w',newline='',encoding='utf8') as stream:
            w=csv.writer(stream)
            w.writerow(['chat_id','Контекст','candidate','probability','fold1','fold2','fold3','fold4','fold5'])
            for i,(p,t) in best.items():
                w.writerow([i,base[i],t,p,*votes[i]])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    backup()
