"""Matched backbone pilot: fit only on opposite-task short examples, test both length tiers."""
from head_eval import Attention, cohort, head_fit, standardized, np, torch, metrics, budget_for
from pathlib import Path
import sys
import subprocess
import json
from statistics import mean
from time import perf_counter


def extract(model, req, layer, shared=False):
    encoded = model.encode(req)
    tokens, spans, start = encoded
    # Hold candidate tokens and query positions fixed; replace just the intent with neutral tokens.
    neutral = model.tokenizer.encode(' text', add_special_tokens=False).ids[0]
    length = len(model.tokenizer.encode(req['state'].get('intent') or '', add_special_tokens=False).ids)
    control = tokens.copy()
    control[start:start+length] = [neutral]*length
    start_time = perf_counter()
    if shared:
        raw, background = model.score(encoded, layer, per_head=True, control=control).numpy().astype(float)
    else:
        raw = model.score(encoded, layer, per_head=True).numpy().astype(float)
        background = model.score((control, spans, start), layer, per_head=True).numpy().astype(float)
    ms = 1000*(perf_counter()-start_time)
    return {'raw':raw, 'contrast':np.log(raw+1e-8)-np.log(background+1e-8)}, ms


def run(root, assets):
    torch.set_num_threads(4)
    smol = Attention(assets/'smol')
    qwen = Attention(assets/'qwen')
    short = list(cohort(root, smol))
    long = list(cohort(root, smol, 3072, 1000))
    cases = short.copy()
    for task in (0,1):
        cases.extend([(g,c) for g,c in long if g==task and len(c[-1][0])>2048][:4])
    assert all(len(qwen.encode(c[1])[0]) <= 4096 for _,c in cases)
    results = []
    for name, model, depth in [('smol',smol,18),('qwen',qwen,14)]:
        outputs = [extract(model,c[1],depth) for _,c in cases]
        weights = []
        for task in (0,1):
            train = [(outputs[i][0],np.array(c[2])) for i,(g,c) in enumerate(short) if g!=task]
            weights.append({k:head_fit([(x[k],y) for x,y in train]) for k in ('raw','contrast')})
        for k in weights[0]:
            a,b = [w[k] for w in weights]
            print(name,k,'head weight cosine',round(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),3),flush=True)
        batch=[]
        for i,(g,(idx,req,y,tool,(lines,ids,_),encoded)) in enumerate(cases):
            x,ms = outputs[i]
            preds={k:(standardized(v)@weights[g][k]).tolist() for k,v in x.items()}
            preds.update(uniform=x['raw'].mean(1).tolist(),neutral_adjusted=x['contrast'].mean(1).tolist(),teacher=y)
            budget=budget_for(tool)
            orders={m:[ids[j] for j in sorted(range(len(y)),key=v.__getitem__,reverse=True)] for m,v in preds.items()}
            batch.append(dict(items=lines,orders=orders,tool=tool,budget=budget,intent=req['state'].get('intent') or req['source']))
            results.append(dict(model=name,group=g,index=idx,long=i>=len(short),ms=ms,ndcg={m:metrics(y,v,req['items'],budget)['ndcg10'] for m,v in preds.items()}))
        proc=subprocess.run(['bun',str(Path(__file__).with_name('replay.ts')),'--sizes'],text=True,capture_output=True,check=True,input=''.join(json.dumps(w)+'\n' for w in batch))
        for row,w,line in zip(results[-len(batch):],batch,proc.stdout.splitlines(),strict=True):
            cuts=json.loads(line)
            if cuts.keys()==w['orders'].keys():
                top=set(w['orders']['teacher'][:10]);row['top']={m:len(top.intersection(c['indices']))/len(top) for m,c in cuts.items()}
        for tier in [False,True]:
            rows=[r for r in results if r['model']==name and r['long']==tier]
            cuts=[r for r in rows if 'top' in r]
            if rows:
                print(name,tier,len(rows),len(cuts),round(float(np.median([r['ms'] for r in rows]))),{m:(round(mean(r['ndcg'][m] for r in rows),3),round(mean(r['top'][m] for r in cuts),3) if cuts else None) for m in preds},flush=True)
        (root/'contrast.json').write_text(json.dumps(results),encoding='utf8')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
