"""Offline pilot on a frozen run. The reserved family is never scored or used for fitting."""
import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from zlib import crc32

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

from rank_eval import leakage, metrics, normalized
from train import trigrams

DIM = 1024
WORDS = re.compile(r'[^\W_]+')
# Common design columns: position, boundary flags, length, blank, and overlap with source and probe.
WIDTH = {'trigram': 11, 'intent': 14, 'context': 23}


def words(text):
    return {x for x in WORDS.findall(text.lower()) if 2 <= len(x) <= 64}


def features(req, mode='context'):
    items = req['items']
    n = len(items)
    state = req['state']
    intent = state.get('intent') or ''
    queries = [req['source'], req['questions']['line']['probe']]
    if mode != 'trigram':
        queries.append(intent)
    if mode == 'context':
        queries.extend([state.get('task') or '', state.get('said') or '', ' '.join(state.get('commands') or [])])
    terms = [words(q) for q in queries]
    token_sets = [words(item) for item in items]
    df = Counter(chain.from_iterable(token_sets))
    idf = {w: math.log((n + 1) / c) for w, c in df.items()}
    dense, buckets = [], []
    for i, (item, tokens) in enumerate(zip(items, token_sets)):
        row = [i / n, i == 0, i == n - 1, math.log1p(len(item)), not tokens]
        for q in terms:
            hits = tokens & q
            row.extend([len(hits), len(hits) / max(1, len(tokens)), math.fsum(idf[w] for w in hits)])
        dense.append(row)
        buckets.append({crc32(t.encode()) % DIM for t in trigrams(item)})
    return np.array(dense), buckets


def matrix(x):
    dense, buckets = x
    result = np.zeros((len(buckets), DIM + dense.shape[1]))
    for i, ids in enumerate(buckets):
        if ids:
            result[i, list(ids)] = 1 / math.sqrt(len(ids))
    result[:, DIM:] = dense
    return result


def fit(groups, labels):
    # Within-request centering cancels query-only effects. Give each ranking equal weight.
    p = DIM + WIDTH['context']
    gram, rhs = np.zeros((p, p)), np.zeros(p)
    for x, scores in zip(groups, labels, strict=True):
        design = matrix(x)
        target = np.asarray(scores)
        design -= design.mean(axis=0)
        target = (target - target.mean()) / max(target.std(), 1e-8)
        gram += (design.T @ design) / len(target)
        rhs += (design.T @ target) / len(target)
    # Ridge with training-only per-column RMS scaling. Solve each nested ablation separately.
    gram.flat[::p+1] += 0.1 * gram.diagonal() + 0.01
    models = {}
    for name, width in WIDTH.items():
        stop = DIM + width
        models[name] = np.linalg.solve(gram[:stop, :stop], rhs[:stop]).tolist()
    return models


def predict(x, name, weights):
    dense, buckets = x
    out = dense[:, :WIDTH[name]] @ np.asarray(weights[DIM:])
    for i, ids in enumerate(buckets):
        if ids:
            out[i] += math.fsum(weights[j] for j in ids) / math.sqrt(len(ids))
    return out.tolist()


def lexical(request):
    query = words(request['state'].get('intent') or request['source'])
    hits = [words(item) & query for item in request['items']]
    frequency = Counter(chain.from_iterable(hits))
    return [math.fsum(1 / frequency[w] for w in group) for group in hits]


def score(req, name, models):
    if name == 'position':
        return list(range(0, -len(req['items']), -1))
    if name == 'lexical':
        return lexical(req)
    return predict(features(req, name), name, models[name])


def average(rows):
    return {key: round(math.fsum(r[key] for r in rows) / len(rows), 6) for key in rows[0]}


def budget_for(source):
    kind = source.split(' ', 1)[0].lower()
    # Base kept sizes, not the valve triggers. Program scaling changes the trigger only.
    return 2000 if kind in ('grep', 'find', 'glob') else 3000


def run(root, output):
    splits = defaultdict(list)
    with (root / 'manifest.jsonl').open(encoding='utf8') as manifest, (root / 'scores.jsonl').open(encoding='utf8') as data:
        for i, (line, raw) in enumerate(zip(manifest, data, strict=True)):
            entry = json.loads(line)
            if entry['index'] != i:
                raise ValueError('Mismatched manifest index')
            if entry['excluded'] or entry['split'] == 'reserved':
                continue
            record = json.loads(raw)
            splits[entry['split']].append((entry, record))
    train, valid = splits['train'], splits['validation']
    if not train or not valid or {e['family'] for e, _ in train} & {e['family'] for e, _ in valid}:
        raise ValueError('Expected disjoint nonempty train and validation families')
    def candidates(rows):
        return [item for _, row in rows for item in row['request']['items']]
    def shape(rows):
        return dict(requests=len(rows), sessions=len({r['sessionId'] for _, r in rows}),
                    families=len({e['family'] for e, _ in rows}), items=sum(len(r['request']['items']) for _, r in rows))
    report = {'train': shape(train), 'validation': shape(valid), 'leakage': leakage(candidates(train), candidates(valid)), 'results': {}}
    seen = {normalized(item) for item in candidates(train)}
    report['tied_maxima'] = sum(scores.count(max(scores)) > 1 for _, row in valid
                                for scores in [row['reply']['answers']['line']['scores']])
    novel = [[i for i, item in enumerate(row['request']['items']) if normalized(item) not in seen] for _, row in valid]
    report['novel_requests_at_least_10'] = sum(len(indices) >= 10 for indices in novel)
    models = fit((features(r['request']) for _, r in train), (r['reply']['answers']['line']['scores'] for _, r in train))
    output.mkdir(mode=0o700, exist_ok=False)
    checkpoint = output / 'ridge.json'
    checkpoint.write_text(json.dumps(dict(version=1, dim=DIM, models=models)), encoding='utf8')
    models = json.loads(checkpoint.read_text(encoding='utf8'))['models']
    for name in ('position', 'lexical', *WIDTH):
        by_session, by_agent, by_tool = defaultdict(list), defaultdict(list), defaultdict(list)
        latency, measurements, unseen = [], [], []
        score(valid[0][1]['request'], name, models)
        for (entry, row), indices in zip(valid, novel, strict=True):
            req = row['request']
            truth = row['reply']['answers']['line']['scores']
            start = time.perf_counter_ns()
            prediction = score(req, name, models)
            latency.append((time.perf_counter_ns() - start) / 1e6)
            outcome = entry['outcome'] or {}
            budget = budget_for(outcome.get('tool') or req['source'])
            result = metrics(truth, prediction, req['items'], budget)
            if len(indices) >= 10:
                unseen.append(metrics([truth[i] for i in indices], [prediction[i] for i in indices],
                                      [req['items'][i] for i in indices], budget))
            measurements.append(result)
            by_session[row['sessionId']].append(result)
            by_agent[outcome.get('agent', 'unknown')].append(result)
            tool = outcome.get('tool')
            by_tool[tool if tool in ('grep', 'bash', 'read', 'eval', 'glob', 'edit') else 'other'].append(result)
        report['results'][name] = dict(request=average(measurements), session=average([average(v) for v in by_session.values()]),
            latency_ms=np.percentile(latency, [50, 95]).round(3).tolist(),
            novel=average(unseen) if unseen else None,
            agents={k: dict(n=len(v), **average(v)) for k, v in by_agent.items()},
            tools={k: dict(n=len(v), **average(v)) for k, v in by_tool.items()})
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path, help='new private output directory')
    args = parser.parse_args()
    run(args.snapshot, args.output)
