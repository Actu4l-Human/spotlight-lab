"""One-shot Qwen vs ridge protocol. All paths are private offline directories."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from held_task import Attention, cohort, extract, features, fit, head_fit, measure, np, predict, standardized, torch
from rank_eval import normalized


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def seal(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
    with path.with_suffix('.sha256').open('x') as stream:
        stream.write(digest(path))


def load(path):
    if digest(path) != path.with_suffix('.sha256').read_text():
        raise ValueError('Changed experiment artifact')
    return json.loads(path.read_text(encoding='utf8'))


def exclusion(identity, previous):
    if not all(identity.get(k) for k in previous):
        return 'unidentified'
    return next((k for k in ('session','task','repo','items') if identity[k] in previous[k]), None)


def interval(values):
    rng = np.random.default_rng(42)
    samples = rng.choice(values, (20000,len(values))).mean(axis=1)
    return np.percentile(samples,[2.5,97.5]).tolist()


def summarize(rows):
    if not rows:
        return {'n':0}
    groups = defaultdict(list)
    differences = []
    for row in rows:
        diff = row['qwen'] - row['ridge']
        groups[row['task']].append(diff)
        differences.append(diff)
    paired = {key:mean(v) for key,v in groups.items()}
    return dict(n=len(rows), per_task=paired, request_delta=mean(differences), task_delta=mean(paired.values()),
                request_interval=interval(differences), task_interval=interval(list(paired.values())) if len(groups)>=10 else None,
                wins_ties_losses=[sum(d>0 for d in differences), differences.count(0), sum(d<0 for d in differences)])


def records(folder, name):
    with (folder/name).open('rb') as stream:
        for line in stream:
            yield json.loads(line)


def item_key(req):
    return sha256(json.dumps(list(map(normalized, req['items']))).encode()).hexdigest()


def inventory(folder):
    sessions = defaultdict(set)
    for row in records(folder,'events'):
        capture = row['event'].get('capture',{})
        sessions[row['sessionId']].add((capture.get('taskId'),capture.get('repoId')))
    return sessions


def signatures(assets):
    here = Path(__file__).parent
    files = [here/name for name in ('prospective.py','held_task.py','attention.py','attention_eval.py','contrast.py',
             'head_eval.py','offline.py','rank_eval.py','objectives.py','offline_data.py','anchor_audit.py','replay.ts','train.py')]
    files.append(here.parent/'extension/window.ts')
    result = {f.name:digest(f) for f in files}
    for model in ('smol','qwen'):
        for file in ('tokenizer.json','model.safetensors'):
            result[model+'/'+file] = digest(assets/model/file)
    return result


def freeze(root, assets):
    dev = root/'attention-01'
    destination = root/'prospective-02'
    destination.mkdir(mode=0o700)
    history = root/'paused-01'
    for folder in (dev, history):
        origin = json.loads((folder/'origin.json').read_text())
        for file in ('events','scores'):
            expected = origin[file] if folder == dev else origin[file]['sha256']
            if digest(folder/file) != expected:
                raise ValueError('Training or historical snapshot changed')
    cases = list(cohort(dev, Attention(assets/'smol')))
    indices = [c[0] for _,c in cases]
    if len(indices)!=24 or indices != [r['index'] for r in json.loads((dev/'attention.json').read_text())]:
        raise ValueError('Training membership changed')
    model = Attention(assets/'qwen')
    ys = [c[2] for _,c in cases]
    w = head_fit([(extract(model,c[1],14)[0]['contrast'], np.asarray(c[2])) for _,c in cases])
    ridge = fit([features(c[1]) for _,c in cases],ys)['context']
    sessions = inventory(history)
    scores = list(records(history,'scores'))
    if not (history/'scores').read_bytes().startswith((dev/'scores').read_bytes()):
        raise ValueError('Incomplete development exclusion')
    prior = dict(session=sorted(set(sessions)|{r['sessionId'] for r in scores}),
                 items=sorted({item_key(r['request']) for r in scores}),
                 task=sorted({t for pairs in sessions.values() for t,_ in pairs if t}),
                 repo=sorted({r for pairs in sessions.values() for _,r in pairs if r}))
    seal(destination/'lock.json',dict(protocol=2,previous=prior,indices=indices,training_sha256=digest(dev/'scores'),
         history_sha256=digest(history/'scores'), signatures=signatures(assets),qwen=w.tolist(),ridge=ridge))
    print('Frozen training rows',len(indices),'exclusion counts',{k:len(v) for k,v in prior.items()})


def upgrade(root, assets):
    old = root/'prospective-01/lock.json'
    lock = load(old)
    current = signatures(assets)
    expected = {**current,
                'prospective.py':'a6a7c36e12af2e9b99b7406341f379c9d072c248341b08383465ad9ea26c2d0b',
                'attention_eval.py':'c19ed9e463ac46ee3bc95d3e9a19d52f6c3ae4819f6feca523ce3955c4f183ab'}
    if lock['signatures'] != expected:
        raise ValueError('Unexpected changes beyond protocol v1 screening')
    dest = root/'prospective-02'
    dest.mkdir(mode=0o700)
    seal(dest/'lock.json', dict(lock, protocol=2, signatures=current, predecessor=digest(old)))


def valid_scores(values, size):
    return (isinstance(values,list) and len(values)==size and
            all(type(x) in (float,int) and 0<=x<=1 for x in values) and len(set(values))>1)


def screen(folder, frozen, assets):
    lock = load(frozen/'lock.json')
    if lock.get('protocol') != 2 or lock['signatures'] != signatures(assets):
        raise ValueError('Protocol, code or model signatures changed')
    previous = {k:set(v) for k,v in lock['previous'].items()}
    sessions = inventory(folder)
    scores = list(records(folder,'scores'))
    repositories = defaultdict(set)
    for labels in sessions.values():
        for task,repo in labels:
            repositories[task].add(repo)
    reasons = Counter()
    ids = {}
    for i,r in enumerate(scores):
        session = r['sessionId']
        labels = sessions.get(session,set())
        task,repo = next(iter(labels)) if len(labels)==1 else (None,None)
        identity = dict(task=task,repo=repo,session=session,items=item_key(r['request']))
        reason = exclusion(identity,previous)
        if not reason and len(repositories[task]) != 1:
            reason = 'conflicting_repository'
        answers = r['reply']['answers']
        if not reason and ('line' not in answers or answers.keys()!=r['request']['questions'].keys() or
                           not all(isinstance(a,dict) and valid_scores(a.get('scores'),len(r['request']['items'])) for a in answers.values())):
            reason = 'invalid_or_flat'
        if reason:
            reasons[reason]+=1
        else:
            ids[i]=identity
    print('Pre-screen',dict(reasons),'remaining',len(ids))
    if not ids:
        return []
    candidates = defaultdict(list)
    repeats = Counter(v['items'] for v in ids.values())
    for g,c in cohort(folder,Attention(assets/'smol'),per_task=len(scores), eligible_indices=ids):
        ident = ids.get(c[0])
        if ident and repeats[ident['items']]==1 and len(set(c[2]))>1:
            candidates[ident['task']].append((g,c))
    # Provisional operational gates, not a power calculation or proof of independence.
    cases = [pair for task in sorted(candidates) if len(candidates[task])>=10 for pair in candidates[task][:12]]
    tasks = {ids[c[0]]['task'] for _,c in cases}
    repos = {ids[c[0]]['repo'] for _,c in cases}
    print('Qualified tasks, repositories, requests:',len(tasks),len(repos),len(cases))
    if len(tasks)<10 or len(repos)<3:
        return []
    return [(ids[c[0]]['task'],c) for _,c in cases]


def evaluate(folder,frozen,assets):
    cases = screen(folder,frozen,assets)
    if not cases:
        raise ValueError('Insufficient independent candidates; no evaluation performed')
    seal(frozen/'population.json',dict(indices=[c[0] for _,c in cases], scores=digest(folder/'scores'), events=digest(folder/'events')))
    lock=load(frozen/'lock.json')
    model=Attention(assets/'qwen')
    predictions=[]
    for _,c in cases:
        x,_=extract(model,c[1],14)
        predictions.append(dict(qwen=standardized(x['contrast'])@lock['qwen'],ridge=predict(features(c[1]),'context',lock['ridge'])))
    results=measure(cases,predictions,individual=True)
    rows=[dict(task=t,index=c[0],**row) for (t,c),row in zip(cases,results,strict=True)]
    seal(frozen/'pairs.json',rows)
    report={key:summarize([dict(task=r['task'],**r[key]) for r in rows if r[key]]) for key in ('ndcg','retention')}
    report['minimum_cuts_met']=report['retention']['n']>=100
    seal(frozen/'summary.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','upgrade','screen','evaluate'])
    parser.add_argument('root',type=Path)
    parser.add_argument('assets',type=Path)
    parser.add_argument('--snapshot',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.action=='upgrade':
        upgrade(args.root,args.assets)
    elif args.action=='freeze':
        freeze(args.root,args.assets)
    elif not args.snapshot:
        parser.error('Specify a frozen --snapshot directory')
    else:
        (evaluate if args.action=='evaluate' else screen)(args.snapshot,args.root/'prospective-02',args.assets)
