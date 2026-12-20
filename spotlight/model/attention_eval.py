"""python attention_eval.py EXPERIMENTS/attention-01 dist (requires local assets)."""
import json
import sys
import subprocess
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from statistics import mean
from hybrid import Encoder, lexical, features, predict, blend, percentile, metrics, np, budget_for
from attention import Attention, torch
from anchor_audit import reconstruct_read
from offline_data import join_requests
from objectives import aligned


def cohort(root, model, limit=2048, per_task=12, excluded_tasks=(), eligible_indices=None):
    scores = list(map(json.loads, (root/'scores').read_bytes().splitlines()))
    obs = []
    with (root/'events').open('rb') as stream:
        for row in map(json.loads,stream):
            e = row['event']
            if e['type'] != 'tool_execution_end':
                continue
            r = e.get('result') or {}
            z = (r.get('details') or {}).get('spotlight') or {}
            original = z.get('original') or {}
            h = original.get('heat','').replace('-','')
            if h and not z.get('scoreFree'):
                obs.append((row['sessionId'], h, (e,original,z)))
    groups = defaultdict(list)
    excluded = Counter()
    # Keep original indices; invalid score vectors must never reach heat reconstruction.
    if eligible_indices is not None:
        scores = [r if i in eligible_indices else {'sessionId':None,'reply':{'answers':{}}} for i,r in enumerate(scores)]
    for i,(e,o,z) in join_requests(scores,obs).items():
        row = scores[i]
        req = row['request']
        task = e.get('capture',{}).get('taskId')
        if not task or task in excluded_tasks or z.get('holdout') or 'line' not in row['reply']['answers']:
            excluded['control_or_label'] += 1
            continue
        y = row['reply']['answers']['line']['scores']
        text = '\n'.join(x['text'] for x in e['result']['content'] if x['type']=='text')
        anchors = e.get('spotlightOriginal',{}).get('candidateAnchors',[])
        tool = e['toolName']
        if tool == 'read':
            evidence = reconstruct_read(o,text,req['items'],z.get('outChars'))
            anchors = evidence.anchors if evidence.confidence == 'complete' else []
        mapping = aligned(req['items'],y,dict(text=text,anchors=anchors,heat=o['heat']))
        if not anchors or not mapping:
            excluded['unverified'] += 1
            continue
        encoded = model.encode(req)
        if len(encoded[0]) > limit:
            excluded[f'over_{limit}'] += 1
            continue
        groups[task].append((i,req,y,tool,mapping,encoded))
    print('groups',list(map(len,groups.values())), 'excluded',excluded,flush=True)
    rng = random.Random(42)
    for group, entries in enumerate(groups.values()):
        for case in rng.sample(entries,min(len(entries),per_task)):
            yield group,case


def run(root, assets):
    torch.set_num_threads(4)
    model = Attention(assets/'smol')
    encoder = Encoder(assets/'minilm')
    weights = json.loads((root.parent/'pilot-04/forward.json').read_text())
    rows, batch, teacher_weights = [], [], []
    for group,(i,q,y,tool,(lines,ids,exact),encoded) in cohort(root,model):
        items = q['items']
        budget = budget_for(tool)
        pred = {'teacher':y,'position':list(range(0,-len(y),-1))}
        elapsed = {}
        start = perf_counter()
        pred['lexical'] = lexical(q)
        elapsed['lexical'] = (perf_counter()-start)*1000
        start = perf_counter()
        x = features(q)
        pred['ridge'] = predict(x,'context',weights['context'])
        elapsed['ridge'] = (perf_counter()-start)*1000
        base = blend(items,pred['lexical'],pred['ridge'],predict(x,'context',weights['pairwise']))
        start = perf_counter()
        pred['mini'] = encoder(q)
        elapsed['mini'] = (perf_counter()-start)*1000
        pred['hybrid'] = .8*base+.2*percentile(pred['mini'])
        for depth in (6,18,30):
            start = perf_counter()
            mass, avg = model.score(encoded,depth)
            elapsed[str(depth)] = (perf_counter()-start)*1000
            pred[f'sum{depth}'], pred[f'avg{depth}'] = mass.tolist(),avg.tolist()
        orders = {m:[ids[j] for j in sorted(range(len(y)),key=p.__getitem__,reverse=True)] for m,p in pred.items()}
        rows.append(dict(index=i,group=group,exact=exact,tokens=len(encoded[0]),ms=elapsed,
                         ranking={m:metrics(y,list(p),items,budget) for m,p in pred.items()}))
        batch.append(dict(items=lines,orders=orders,tool=tool,budget=budget,intent=q['state'].get('intent') or q['source']))
        teacher_weights.append(dict(zip(ids,y)))
    proc = subprocess.run(['bun',str(Path(__file__).with_name('replay.ts')),'--sizes'],input=''.join(json.dumps(c)+'\n' for c in batch),text=True,capture_output=True,check=True)
    for row,case,weights,line in zip(rows,batch,teacher_weights,proc.stdout.splitlines(),strict=True):
        cuts=json.loads(line)
        if case['orders'].keys()!=cuts.keys():continue
        top=set(case['orders']['teacher'][:10]);row['cuts']={}
        for name,cut in cuts.items():
            assert cut['chars']<=case['budget']
            mass = sum(weights[i] for i in cut['indices']) / sum(weights.values())
            row['cuts'][name]=[len(top.intersection(cut['indices']))/len(top),cut['chars'],mass]
    (root/'attention.json').write_text(json.dumps(rows),encoding='utf8')
    cuts=[r for r in rows if 'cuts' in r]
    print('requests',len(rows),'cuts',len(cuts),'exact',sum(r['exact'] for r in rows))
    if not rows:
        raise ValueError('No eligible labeled requests')
    for m in rows[0]['ranking']:
        print(m,*[round(mean(r['ranking'][m][k] for r in rows),4) for k in ('spearman','ndcg10')],*[round(mean(r['cuts'][m][i] for r in cuts),4) for i in (0,1,2)] if cuts else [])
    print('median ms',{m:round(float(np.median([r['ms'][m] for r in rows])),2) for m in rows[0]['ms']})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
