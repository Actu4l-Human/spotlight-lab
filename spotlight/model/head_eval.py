"""Run on attention-01 and the local SmolLM2 directory, without updating the backbone."""
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean

from attention_eval import Attention, cohort, torch, np, metrics, budget_for, features, predict
from offline import fit


def standardized(x):
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-9)


def head_fit(samples):
    # Per-request centering/scaling, fixed ridge penalty and equal request weights.
    gram = np.zeros((samples[0][0].shape[1],) * 2)
    rhs = np.zeros(len(gram))
    for x, y in samples:
        z = standardized(x)
        gram += z.T @ z / len(y)
        rhs += z.T @ standardized(y) / len(y)
    return np.linalg.solve(gram + .1 * len(samples) * np.eye(len(rhs)), rhs)


def run(root, model):
    torch.set_num_threads(4)
    for name, digest in json.loads((root/'origin.json').read_text()).items():
        if sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Snapshot changed')
    pilot = json.loads((root/'attention.json').read_text())
    cases = list(cohort(root, model))
    assert [(g, c[0]) for g, c in cases] == [(r['group'],r['index']) for r in pilot]
    assert {g for g, _ in cases} == {0,1}
    matrices, context = [], []
    for _, (_, req, _, _, _, encoded) in cases:
        heads = np.column_stack([model.score(encoded, d, per_head=True).numpy() for d in (6,18,30)]).astype(float)
        shared = heads.reshape(len(heads),3,9).mean(2)
        matrices.append({'shared': shared, 'heads': heads})
        context.append(features(req))
    results, windows, weights = [], [], []
    for group in (0,1):
        train = [i for i,(g,_) in enumerate(cases) if g != group]
        ys = [np.asarray(cases[i][1][2]) for i in train]
        w = {m: head_fit([(matrices[i][m],y) for i,y in zip(train,ys)]) for m in ('shared','heads')}
        weights.append({m:v.tolist() for m,v in w.items()})
        ridge = fit([context[i] for i in train],ys)['context']
        for i,(g,(idx,q,y,tool,(lines,ids,_),_)) in enumerate(cases):
            if g != group:
                continue
            preds = {m:(standardized(matrices[i][m]) @ v).tolist() for m,v in w.items()}
            preds.update(context=predict(context[i],'context',ridge), uniform=matrices[i]['shared'][:,1].tolist(), teacher=y)
            orders = {m:[ids[j] for j in sorted(range(len(y)),key=p.__getitem__,reverse=True)] for m,p in preds.items()}
            budget = budget_for(tool)
            windows.append(dict(items=lines,orders=orders,tool=tool,budget=budget,intent=q['state'].get('intent') or q['source']))
            results.append(dict(index=idx,group=g,ndcg={m:metrics(y,p,q['items'],budget)['ndcg10'] for m,p in preds.items()}))
    proc = subprocess.run(['bun',str(Path(__file__).with_name('replay.ts')),'--sizes'], check=True, capture_output=True,
                          text=True,input=''.join(json.dumps(w)+'\n' for w in windows))
    for r,w,line in zip(results,windows,proc.stdout.splitlines(),strict=True):
        selected = json.loads(line)
        if selected.keys() == w['orders'].keys():
            top = set(w['orders']['teacher'][:10])
            r['top'] = {m:len(top.intersection(sel['indices']))/len(top) for m,sel in selected.items()}
    assert {r['index'] for r in results if 'top' in r} == {r['index'] for r in pilot if 'cuts' in r}
    for group in [0,1,None]:
        rows = [r for r in results if group is None or r['group']==group]
        cuts = [r for r in rows if 'top' in r]
        print(group,len(rows),len(cuts),{m:(round(mean(r['ndcg'][m] for r in rows),4),round(mean(r['top'][m] for r in cuts),4)) for m in preds})
    (root/'head-fit.json').write_text(json.dumps(dict(weights=weights,results=results)),encoding='utf8')


if __name__ == '__main__':
    run(Path(sys.argv[1]),Attention(Path(sys.argv[2])))
