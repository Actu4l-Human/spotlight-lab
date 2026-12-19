"""Frozen pilot-02: two directional family transfers, never score the reserved partition."""
import json
import random
import subprocess
import sys
from time import perf_counter_ns
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from offline import WIDTH, DIM, budget_for, features, fit, lexical, matrix, np, predict
from offline_data import heat
from rank_eval import metrics
from neural import train_neural


def train_objectives(groups, labels):
    # Sparse teacher preferences: up to 512 pairs per request, half anchored at the top ten.
    rng = np.random.default_rng(42)
    batches = []
    for x, y in zip(groups, labels, strict=True):
        n = len(y)
        i, j = rng.integers(n, size=(2, min(512, n * 3)))
        i[::2] = rng.choice(np.argsort(y)[-10:], size=len(i[::2]))
        valid = y[i] != y[j]
        if not valid.any():
            i, j = np.array([y.argmax()]), np.array([y.argmin()])
        else:
            i, j = i[valid], j[valid]
        win = np.where(y[i] > y[j], i, j)
        lose = np.where(y[i] > y[j], j, i)
        target = np.exp((y - y.max()) / .15)
        batches.append((matrix(x).astype('f'), win, lose, target / target.sum()))
    scale = np.sqrt(np.mean([a.var(axis=0) for a, *_ in batches], axis=0) + .0001)
    for a, *_ in batches:
        a /= scale
    weights = np.zeros((DIM + WIDTH['context'], 2), dtype='f')
    # Each objective averages over whole requests, not individual rows.
    for _ in range(15):
        for k in rng.permutation(len(batches)):
            a, win, lose, target = batches[k]
            logits = a @ weights
            diff = logits[win, 0] - logits[lose, 0]
            error = 1 / (1 + np.exp(np.clip(diff, -40, 40))) / len(win)
            grad = np.empty_like(logits)
            grad[:, 0] = np.bincount(lose, error, len(a)) - np.bincount(win, error, len(a))
            prob = np.exp(logits[:, 1] - logits[:, 1].max())
            grad[:, 1] = prob / prob.sum() - target
            weights -= .00025 * (a.T @ grad + .1 * weights)
    if not np.isfinite(weights).all():
        raise ValueError('Nonfinite model')
    return dict(zip(('pairwise', 'listwise'), (weights / scale[:, None]).T.tolist()))


def aligned(items, truth, event):
    # Recover candidate coordinates, never infer the missing content of an unscored line.
    mask = event.get('heat', '')
    if (not isinstance(mask, str) or not mask or len(items) != len(truth) or len(truth) < 2
            or mask.replace('-', '') != heat(truth) or any('\n' in item for item in items)):
        return None
    indices = [i for i, ch in enumerate(mask) if ch != '-']
    text = event.get('text')
    rendered = text.replace('\r\n', '\n').split('\n') if isinstance(text, str) else []

    # The recorder emits ordered pairs of rendered row and wire candidate ordinal.
    # The two coordinate systems can only be equated if the entire render is verified.
    anchors = event.get('anchors', ())
    if not isinstance(anchors, (list, tuple)):
        return None
    previous_row = previous_candidate = -1
    for anchor in anchors:
        if not isinstance(anchor, (list, tuple)) or len(anchor) != 2:
            return None
        row, candidate = anchor
        if (type(row) is not int or not previous_row < row < len(rendered)
                or type(candidate) is not int or not previous_candidate < candidate < len(items)
                or rendered[row] != items[candidate]):
            return None
        previous_row, previous_candidate = row, candidate

    # Some renders include a newline terminator that is not represented in the heat.
    terminal = len(rendered) == len(mask) + 1 and rendered[-1] == ''
    if len(rendered) - terminal == len(mask) and all(rendered[i] == item for i, item in zip(indices, items)):
        # A shaped render can have the same row count (e.g. a one-line gap), so a
        # known placeholder is not authoritative text at an unscored coordinate.
        import re

        marker = re.compile(r'^(?:… \[(?:lines? )?\d+(?:-\d+)?\]|↺ :\d+(?:-\d+)?|\[cut: .+\])$'
                            r'| …\[\+[\d,]+ chars: line \d+\]$')
        if not any(ch == '-' and marker.search(row) for ch, row in zip(mask, rendered)):
            if any(row != indices[candidate] for row, candidate in anchors):
                return None
            if terminal:
                rendered.pop()
            return rendered, indices, True

    rows = [''] * len(mask)
    for i, item in zip(indices, items):
        rows[i] = item
    return rows, indices, False


def evaluate(root, name, train, valid, events):
    groups = [features(req) for req, _, _ in train]
    labels = [scores for _, scores, _ in train]
    models = fit(groups, labels)
    models.update(train_objectives(groups, labels))
    (root / f'{name}.json').write_text(json.dumps(models), encoding='utf8')
    rng = random.Random(42)
    neural = train_neural([req for req, _, _ in train], labels, root / f'{name}.pt')
    timings = defaultdict(list)
    neural(valid[0][0])
    cases, targets = [], []
    metrics_by_model = defaultdict(list)
    coverage = Counter()
    for req, y, key in valid:
        items = req['items']
        tool = events.get(key, {}).get('tool', 'unknown')
        budget = budget_for(tool if tool != 'unknown' else req['source'])
        start = perf_counter_ns()
        neural_scores = neural(req)
        timings['neural'].append((perf_counter_ns() - start) / 1e6)
        start = perf_counter_ns()
        x = features(req)
        feature_time = perf_counter_ns() - start
        predictions = {'random': [rng.random() for _ in items], 'position': list(range(0, -len(items), -1)),
                       'lexical': lexical(req), 'teacher': y.tolist()}
        predictions['neural'] = list(neural_scores)
        for model, weights in models.items():
            start = perf_counter_ns()
            predictions[model] = predict(x, 'context' if model in ('pairwise', 'listwise') else model, weights)
            timings[model].append((feature_time + perf_counter_ns() - start) / 1e6)
        for model, pred in predictions.items():
            metrics_by_model[model].append(metrics(y.tolist(), pred, items, budget))
        mapping = aligned(items, y.tolist(), events.get(key, {}))
        if not mapping:
            coverage['unaligned'] += 1
            continue
        rows, indices, exact = mapping
        coverage['exact' if exact else 'reconstructed'] += 1
        orders = {m: [indices[i] for i in sorted(range(len(items)), key=p.__getitem__, reverse=True)] for m, p in predictions.items()}
        cases.append(dict(items=rows, orders=orders, tool=tool, budget=budget, intent=req['state'].get('intent') or req['source']))
        targets.append(set(orders['teacher'][:10]))
    proc = subprocess.run(['bun', str(Path(__file__).with_name('replay.ts')), '--sizes'], text=True, capture_output=True, check=True,
                          input=''.join(json.dumps(c)+'\n' for c in cases))
    retained = defaultdict(list)
    inclusive = defaultdict(list)
    rendered = defaultdict(list)
    for case, target, line in zip(cases, targets, proc.stdout.splitlines(), strict=True):
        selected = json.loads(line)
        tool = case['tool'] if case['tool'] in ('grep','read','bash') else 'other'
        for model in case['orders']:
            if model in selected:
                shown = set(selected[model]['indices'])
                inclusive[model].append(len(target & shown) / len(target))
                rendered[model].append(selected[model]['chars'])
            else:
                inclusive[model].append(1.0)
                rendered[model].append(len('\n'.join(case['items']).encode('utf-16-le')) // 2)
        if selected.keys() != case['orders'].keys():
            coverage['bypass_'+tool] += 1
            continue
        coverage['cuts_'+tool] += 1
        for model, rows in selected.items():
            retained[model].append(len(target.intersection(rows['indices']))/len(target))
    result = dict(train=len(train), validation=len(valid), coverage=dict(coverage), metrics={})
    for m, values in metrics_by_model.items():
        result['metrics'][m] = {k: round(mean(r[k] for r in values), 4) for k in values[0]}
        result['metrics'][m]['window_top10'] = round(mean(retained[m]), 4) if retained[m] else None
        result['metrics'][m]['including_bypass'] = round(mean(inclusive[m]), 4) if inclusive[m] else None
        result['metrics'][m]['rendered_chars'] = sum(rendered[m])
        if m in timings:
            result['metrics'][m]['ms'] = np.percentile(timings[m], [50, 95]).round(3).tolist()
    print(name, json.dumps(result))
    (root / f'{name}-report.json').write_text(json.dumps(result, indent=2), encoding='utf8')


def run(root):
    families, events = defaultdict(list), {}
    with (root/'manifest.jsonl').open(encoding='utf8') as manifest, (root/'scores.jsonl').open(encoding='utf8') as scores:
        for m, raw in zip(manifest, scores, strict=True):
            entry = json.loads(m)
            if entry['excluded'] or entry['split'] == 'reserved':
                continue
            r = json.loads(raw)
            key = r['sessionId'], (entry['outcome'] or {}).get('call')
            families[entry['family']].append((r['request'], np.asarray(r['reply']['answers']['line']['scores']), key))
            if key[1]:
                events[key] = {}
    with (root/'events.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r = json.loads(line)
            if r.get('version') != 2:
                continue
            e = r['event']
            key = r['sessionId'], e['toolCallId']
            if key not in events:
                continue
            if e['type'] == 'tool_result':
                events[key]['text'] = '\n'.join(b['text'] for b in e['content'] if b['type'] == 'text')
                events[key]['anchors'] = e.get('spotlightOriginal', {}).get('candidateAnchors', [])
            if e['type'] == 'tool_execution_end':
                events[key].update(tool=e['toolName'], heat=e['result']['details']['spotlight']['original']['heat'])
    a, b, *rest = sorted(families.values(), key=len, reverse=True)
    extra = [row for group in rest for row in group]
    evaluate(root, 'forward', a + extra, b, events)
    evaluate(root, 'reverse', b + extra, a, events)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
