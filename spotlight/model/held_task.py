"""Predeclared third-task check: Qwen layer 14, all contrast heads, versus matched ridge."""
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from contrast import extract
from head_eval import Attention, cohort, head_fit, standardized, np, torch, metrics, budget_for, features, predict, fit


def measure(cases, predictions, *, individual=False):
    batch = []
    scores = []
    for (_, (_, req, truth, tool, (lines, ids, _), _)), pred in zip(cases, predictions, strict=True):
        budget = budget_for(tool)
        orders = {m: [ids[i] for i in sorted(range(len(y)),key=y.__getitem__,reverse=True)]
                  for m,y in dict(pred, teacher=truth).items()}
        batch.append(dict(items=lines, orders=orders, tool=tool, budget=budget, intent=req['state'].get('intent') or req['source']))
        scores.append({m:metrics(truth,list(y),req['items'],budget)['ndcg10'] for m,y in pred.items()})
    if not scores:
        return {'requests':0}
    result = subprocess.run(['bun',str(Path(__file__).with_name('replay.ts'))],check=True,text=True,capture_output=True,
                            input=''.join(json.dumps(b)+'\n' for b in batch))
    cuts=[]
    pairs=[]
    for score,b,line in zip(scores,batch,result.stdout.splitlines(),strict=True):
        kept=json.loads(line)
        if kept.keys()==b['orders'].keys():
            top=set(b['orders']['teacher'][:10])
            cuts.append({m:len(top.intersection(ids))/len(top) for m,ids in kept.items()})
        pairs.append({'ndcg':score,'retention':cuts[-1] if kept.keys()==b['orders'].keys() else None})
    if individual:
        return pairs
    return dict(requests=len(scores),cuts=len(cuts),models={m:[round(mean(r[m] for r in scores),4),
                round(mean(r[m] for r in cuts),4) if cuts else None] for m in scores[0]})


def run(root, assets):
    torch.set_num_threads(4)
    dev=root/'attention-01'
    result=root/'attention-02'/'locked.json'
    if result.exists():
        raise FileExistsError('Evaluation already recorded')
    tokenizer=Attention(assets/'smol')
    model=Attention(assets/'qwen')
    cases=list(cohort(dev,tokenizer))
    assert [c[0] for g,c in cases]==[r['index'] for r in json.loads((dev/'attention.json').read_text())]
    xs=[]; ys=[]; times=[]; differences=[]
    for i,(g,c) in enumerate(cases):
        feat,ms=extract(model,c[1],14,shared=True)
        if i%4==0:
            ref,ref_ms=extract(model,c[1],14)
            times.append((ms,ref_ms))
            differences.append(abs(feat['contrast']-ref['contrast']).max())
        xs.append(feat['contrast']);ys.append(np.asarray(c[2]))
    print('median paired ms',list(map(median,zip(*times))),'max log delta',max(differences),flush=True)
    preds=[{} for _ in cases]
    for g in (0,1):
        w=head_fit([(xs[i],ys[i]) for i,(group,_) in enumerate(cases) if g!=group])
        for n in (1,4,8,14):
            sel=np.argsort(-abs(w))[:n]
            for i,(group,_) in enumerate(cases):
                if group==g:
                    preds[i][str(n)]=standardized(xs[i])[:,sel]@w[sel]
    print('development ablation',measure(cases,preds),flush=True)
    weights=head_fit(list(zip(xs,ys)))
    ridge=fit([features(c[1]) for _,c in cases],ys)['context']
    tasks={r['event']['capture']['taskId'] for r in map(json.loads,(dev/'events').read_bytes().splitlines())}
    held=list(cohort(result.parent,tokenizer,excluded_tasks=tasks))
    predictions=[]
    for _,c in held:
        # Use original two-pass inference for the locked test, independent of cache numerics.
        x,_=extract(model,c[1],14)
        predictions.append(dict(qwen=standardized(x['contrast'])@weights,ridge=predict(features(c[1]),'context',ridge)))
    report=measure(held,predictions)
    result.write_text(json.dumps(report));print('third task',report)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
