"""Обучение адаптеров Qwen с замороженной основной моделью."""
import os,sys,random,time,math,json,csv,zipfile,hashlib
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer,get_cosine_schedule_with_warmup

smoke='--smoke' in sys.argv
device='cpu' if smoke else 'cuda'
start=time.monotonic()
torch.set_num_threads(4)
torch.manual_seed(723)
name=os.environ['SMOKE_MODEL'] if smoke else 'Qwen/Qwen2.5-1.5B-Instruct'
if not smoke:
    print(torch.cuda.get_device_name(0))
data=json.loads(Path('data.json').read_text())
out=Path('v10_results')
out.mkdir(exist_ok=True)
archive=Path(os.environ.get('V10_ARCHIVE','V10_results.zip'))
tok=AutoTokenizer.from_pretrained(name)
def enc(text):
    return tok.encode(text,add_special_tokens=False)
digits=[enc(str(i)) for i in range(8)]
assert all(len(t)==1 for t in digits)
prefix=enc('<|im_start|>system\nВыбери максимальную приемлемую цену самого покупателя или его бюджет. Исключи скидку, доставку, доплату, отказ и чужую цену. Верни номер варианта.<|im_end|>\n<|im_start|>user\n')
def tokenize(r):
    end=enc('\n0: NONE\n'+'\n'.join(f'{j}: {t}' for j,t in enumerate(r['options'],1))+'<|im_end|>\n<|im_start|>assistant\n')
    head=prefix+enc(r['cat']+'\n')
    budget=768-len(head)-len(end)
    assert budget>40
    messages=r['messages']
    text=''.join(('Продавец: ' if m['side'] else 'Покупатель: ')+m['text']+'\n' for m in messages)
    body=enc(text)
    if len(body)>budget:

        m,a,b=r['pos'][r['focus']]
        offset=sum(len(('Продавец: ' if x['side'] else 'Покупатель: ')+x['text']+'\n') for x in messages[:m])
        center=len(enc(text[:offset+len('Покупатель: ')+a]))
        lo=max(0,min(center-budget//2,len(body)-budget))
        body=body[lo:lo+budget]
    return head+body+end

class LoRA(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.A=nn.Linear(base.in_features,32,bias=False,device=device,dtype=torch.float32)
        self.B=nn.Linear(32,base.out_features,bias=False,device=device,dtype=torch.float32)
        nn.init.zeros_(self.B.weight)
        self.drop=nn.Dropout(.05)
    def forward(self,x):
        return self.base(x)+2*self.B(self.A(self.drop(x.float()))).to(x.dtype)

model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32 if smoke else torch.float16,
        attn_implementation='sdpa').to(device)
model.requires_grad_(False)
model.config.use_cache=False
for layer in model.model.layers:
    for key in ['q_proj','k_proj','v_proj','o_proj']:
        setattr(layer.self_attn,key,LoRA(getattr(layer.self_attn,key)))
params={k:p for k,p in model.named_parameters() if p.requires_grad}
assert len(params)==8*len(model.model.layers)
print('LoRA parameters',sum(p.numel() for p in params.values()))
head_weight=model.get_output_embeddings().weight[[t[0] for t in digits]].detach().float()
def batches(rows,seed=None):
    active=[r for r in rows if r['options']]
    rng=random.Random(seed)
    if seed is not None:
        rng.shuffle(active)
    parts=[]
    for i in range(0,len(active),120):
        block=sorted(active[i:i+120],key=lambda r:len(r['ids']))
        for j in range(0,len(block),2):
            parts.append(block[j:j+2])
    if seed is not None:
        rng.shuffle(parts)
    return parts

def predict(batch):
    n=max(len(r['ids']) for r in batch)
    tokens=torch.tensor([r['ids']+[tok.pad_token_id]*(n-len(r['ids'])) for r in batch],device=device)
    last=torch.tensor([len(r['ids'])-1 for r in batch],device=device)
    mask=torch.arange(n,device=device)[None,:]<=last[:,None]
    with torch.autocast('cuda',dtype=torch.float16,enabled=not smoke):
        states=model.model(input_ids=tokens,attention_mask=mask.long(),use_cache=False).last_hidden_state
    z=F.linear(states[torch.arange(len(batch),device=device),last].float(),head_weight)
    limits=torch.tensor([len(r['options']) for r in batch],device=device)
    return z.masked_fill(torch.arange(8,device=device)[None,:]>limits[:,None],-1e4)

def metrics(rows,p):
    c=sum(p[r['id']]==r['gold']!='NONE' for r in rows)
    total=sum(int(p[r['id']]!='NONE')+int(r['gold']!='NONE') for r in rows)
    f=2*c/max(1,total)
    return dict(correct=c,missed=sum(p[r['id']]=='NONE'!=r['gold'] for r in rows),
        extra=sum(p[r['id']]!='NONE'==r['gold'] for r in rows),
        wrong=sum(p[r['id']]!=r['gold'] and 'NONE' not in (p[r['id']],r['gold']) for r in rows),
        Services=f,macro=(f+sum(v['f1'] for v in data['val_other'].values()))/4,
        fixed=sum(p[r['id']]==r['gold']!=r['base'] for r in rows),
        broken=sum(p[r['id']]!=r['gold']==r['base'] for r in rows))

@torch.no_grad()
def evaluate(epoch):
    model.eval()
    report={}
    for split in ['val','test']:
        rows=data[split]
        scores={}
        for batch in batches(rows):
            prob=predict(batch).softmax(-1)
            assert torch.isfinite(prob).all()
            for r,v in zip(batch,prob.tolist()):
                scores[r['id']]=dict(zip(['NONE']+r['options'],v))
        (out/f'{split}_scores_{epoch}.json').write_text(json.dumps(scores,ensure_ascii=False))
        for variant in ('baseline','lora','guard','rerank'):
            pred=data[split+'_base'].copy()
            for r in rows:
                key=r['id']
                if key not in scores or variant=='baseline':
                    continue
                q=scores[key]
                t=max(q,key=q.get)
                old=pred[key]
                if variant=='lora' or (q[t]>=.95 and old in q and
                    (variant=='guard' or 'NONE' not in (t,old))):
                    pred[key]=t
            stats={'changes':sum(pred[r['id']]!=r['base'] for r in rows)}
            if split=='val':
                stats.update(metrics(rows,pred))
            report[split+'_'+variant]=stats
            print(split,variant,stats)
            if variant!='baseline':
                with (out/f'{split}_{variant}_{epoch}.csv').open('w',newline='',encoding='utf8') as stream:
                    w=csv.writer(stream)
                    w.writerow(['chat_id','target_price'])
                    w.writerows(pred.items())
    (out/f'report_{epoch}.json').write_text(json.dumps(report,indent=2))
    from safetensors.torch import save_file
    save_file({k:p.detach().cpu().contiguous() for k,p in params.items()},str(out/f'lora_{epoch}.safetensors'),
              metadata={'model':name,'rank':'32','alpha':'64','type':'custom_qkvo','smoke':str(smoke)})
    temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            z.write(p,p.name)
        z.write(__file__,'train.py')
        z.write('order.py')
    temp.replace(archive)
    print('Saved',archive,'elapsed minutes',round((time.monotonic()-start)/60,1))

for split in ['train','val','test']:
    active=[r for r in data[split] if r['options']]
    if smoke:
        active=([next(r for r in active if r['gold']=='NONE'),next(r for r in active if r['gold']!='NONE' and len(r['options'])>=2)] if split=='train' else active[:2])
        data[split]=active
    if split!='train':
        for r in active:
            r['ids']=tokenize(r)
    print(split,len(active))
epochs=2 if smoke else 4
from order import permute
n=len(data['train'])
positive=sum(r['gold']!='NONE' for r in data['train'])
weights=torch.tensor([n/(2*(n-positive)), n/(2*positive)],device=device)
print('Class weights NONE / offer',weights.tolist())
steps=math.ceil(n/16)*epochs
opt=torch.optim.AdamW(params.values(),lr=5e-5,weight_decay=.01)
scheduler=get_cosine_schedule_with_warmup(opt,0 if smoke else max(1,int(.06*steps)),steps)
scaler=torch.amp.GradScaler('cuda',enabled=not smoke)
for epoch in range(1,epochs+1):
    model.eval()
    for module in model.modules():
        if isinstance(module,LoRA):
            module.train()
    t=time.monotonic()
    examples=list(permute(data['train'], epoch))
    for row in examples:
        row['ids']=tokenize(row)
    bs=batches(examples,723+epoch)
    for k,batch in enumerate(bs,1):
        y=torch.tensor([r['label'] for r in batch],device=device)
        loss=(F.cross_entropy(predict(batch),y,reduction='none')*weights[(y>0).long()]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('loss')
        scaler.scale(loss/min(8,len(bs)-8*((k-1)//8))).backward()
        if k%8==0 or k==len(bs):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
            old=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=old:
                scheduler.step()
            opt.zero_grad(set_to_none=True)
        if k==40 or k%200==0:
            print(epoch,k,len(bs),'loss',round(loss.item(),3),'мин до конца обучения эпохи',round((time.monotonic()-t)*(len(bs)-k)/k/60,1))
    assert any(torch.count_nonzero(p).item() for k,p in params.items() if k.endswith('B.weight'))
    evaluate(epoch)
