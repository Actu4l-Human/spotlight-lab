"""Compare greedy packing and the native selector on frozen validation candidates only."""
import json
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from offline import score, budget_for
from rank_eval import metrics


def replay(root):
    models = json.loads((root / 'validation/ridge.json').read_text())['models']
    rng = random.Random(42)
    cases, details = [], []
    with (root / 'manifest.jsonl').open(encoding='utf8') as manifest, (root / 'scores.jsonl').open(encoding='utf8') as data:
        for m, raw in zip(manifest, data, strict=True):
            entry = json.loads(m)
            if entry['split'] != 'validation' or entry['excluded']:
                continue
            row = json.loads(raw)
            req = row['request']
            items, truth = req['items'], row['reply']['answers']['line']['scores']
            tool = (entry['outcome'] or {}).get('tool') or req['source'].split(' ', 1)[0]
            budget = budget_for(tool)
            chars = len('\n'.join(items).encode('utf-16-le')) // 2
            predictions = {name: score(req, name, models) for name in ('position', 'lexical', *models)}
            predictions.update(random=[rng.random() for _ in items], teacher=truth)
            orders = {name: sorted(range(len(items)), key=values.__getitem__, reverse=True) for name, values in predictions.items()}
            cases.append(dict(items=items, intent=req['state'].get('intent') or req['source'], tool=tool, budget=budget, orders=orders))
            details.append(dict(index=entry['index'], chars=chars, budget=budget, fraction=budget/max(chars, 1),
                                greedy={name: metrics(truth, pred, items, budget)['recall_budget'] for name, pred in predictions.items()}))
    result = subprocess.run(['bun', str(Path(__file__).with_suffix('.ts'))], check=True, input=''.join(json.dumps(c)+'\n' for c in cases), text=True, capture_output=True)
    for case, info, line in zip(cases, details, result.stdout.splitlines(), strict=True):
        selections = json.loads(line)
        if selections.keys() != case['orders'].keys() or not selections['teacher']:
            continue
        target = set(selections['teacher'])
        top = set(case['orders']['teacher'][:10])
        info['window'] = {name: len(target.intersection(indices))/len(target) for name, indices in selections.items()}
        info['top10'] = {name: len(top.intersection(indices))/len(top) for name, indices in selections.items()}
    for metric in ('greedy', 'window', 'top10'):
        subset = [r for r in details if metric in r]
        print(metric, len(subset), {k: round(mean(r[metric][k] for r in subset), 4) for k in subset[0][metric]})
    fractions = [r['fraction'] for r in details]
    print('budget/input p10,50,90', np.percentile(fractions,[10,50,90]), 'fully fit', sum(v>=1 for v in fractions))
    (root / 'validation/replay.json').write_text(json.dumps(details, indent=2), encoding='utf8')


if __name__ == '__main__':
    replay(Path(sys.argv[1]))
