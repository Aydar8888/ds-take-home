"""Сводные показатели диалогов."""
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from experiments.candidates import money_features

def summarize() -> pd.DataFrame:
    rows=[]
    for split in ('train','val','test'):
        df=pd.read_csv(f'data/raw/{split}.csv',dtype=str,keep_default_na=False)
        for v,g in df.groupby('vertical'):
            msgs=g.payload.map(json.loads)
            row=dict(split=split,vertical=v,n=len(g),duplicates=g.chat_id.duplicated().sum(),
                     median=msgs.map(len).median(),p95=msgs.map(len).quantile(.95),
                     no_buyer=msgs.map(lambda ms:all(m['side'] for m in ms)).sum())
            if split!='test':
                y=g.target[g.target!='NONE']
                row.update(positive=len(y),rate=len(y)/len(g),
                    outside=sum(not any(not m['side'] and t in m['text'] for m in msgs[i]) for i,t in y.items()))
                if split=='val':
                    row['covered']=sum(any(s.text==t for s in money_features(msgs[i])[0]) for i,t in y.items())
            rows.append(row)
    return pd.DataFrame(rows)

def plot(df: pd.DataFrame) -> plt.Figure:
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for ax,col,title in zip(axes,['rate','p95'],['Диалоги с ценой, %','Длина диалога, 95-й перцентиль']):
        table=df.pivot(index='vertical',columns='split',values=col)
        table=table[['train','val']]*100 if col=='rate' else table[['train','val','test']]
        table.plot.barh(ax=ax,color=['#193954','#00a887','#f2aa45'],width=.74)
        ax.set(title=title,ylabel='')
        ax.spines[['top','right','left']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    return fig

if __name__=='__main__':
    Path('reports').mkdir(exist_ok=True)
    df=summarize()
    df.to_csv('reports/eda.csv',index=False)
    plot(df).savefig('reports/eda.png',dpi=160)
    print(df.to_string(index=False))
