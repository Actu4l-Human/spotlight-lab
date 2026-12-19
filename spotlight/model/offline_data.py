"""Freeze complete local records without renaming or locking collector files."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def snapshot(source, target, size):
    with source.open('rb') as src, target.open('xb') as dst:
        while src.tell() < size:
            line = src.readline(size - src.tell())
            if not line.endswith(b'\n'):
                break
            dst.write(line)


def freeze(directory, name):
    if not re.fullmatch('[a-zA-Z0-9_-]+', name):
        raise ValueError('Use a simple new run name')
    root = directory / 'experiments' / name
    files = list(directory.glob('spotlight-scores-*.jsonl'))
    if len(files) != 1:
        raise ValueError('Choose a private capture folder with one matching file pair')
    scores = files[0]
    events = directory / scores.name.replace('scores-', 'train-', 1)
    if not events.exists():  # Standalone CLI uses independent UUIDs, unlike the local launcher.
        candidates = list(directory.glob('spotlight-train-*.jsonl'))
        if len(candidates) != 1:
            raise ValueError('Cannot identify a unique events file')
        events = candidates[0]
    sizes = scores.stat().st_size, events.stat().st_size
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot(scores, root / 'scores.jsonl', sizes[0])
    snapshot(events, root / 'events.jsonl', sizes[1])
    return root


def families(agents, tasks):
    # Main agent IDs repeat across sessions. Require a unique parent task referencing the child ID.
    roots = {s: s for s, (kind, _) in agents.items() if kind == 'main'}
    for session, (kind, agent) in agents.items():
        if kind != 'sub' or not agent:
            continue
        literal = json.dumps(agent, ensure_ascii=False)
        parents = {owner for owner, body in tasks if literal in body and owner in roots}
        if len(parents) == 1:
            roots[session] = roots[parents.pop()]
    return roots


def heat(values):
    ordered = sorted(values)
    ranks = {}
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[ordered[i]] = math.floor(9 * ((i + j) / 2 / (len(values) - 1)) + 0.5)
        i = j + 1
    return ''.join(str(ranks[v]) for v in values)


def join_requests(rows, observations):
    index = defaultdict(set)
    for i, row in enumerate(rows):
        for answer in row['reply']['answers'].values():
            values = answer['scores']
            if len(set(values)) > 1:
                index[row['sessionId'], heat(values)].add(i)
    candidates = defaultdict(list)
    for session, fingerprint, data in observations:
        ids = index.get((session, fingerprint), ())
        if len(ids) == 1:
            candidates[next(iter(ids))].append(data)
    return {i: hits[0] for i, hits in candidates.items() if len(hits) == 1}


def split(rows, roots):
    # Assign by request counts only, never by observed ranking quality.
    counts = Counter(roots[r['sessionId']] for r in rows if r['sessionId'] in roots)
    if len(counts) < 3:
        raise ValueError('Need three distinct root groups')
    ordered = sorted(counts, key=lambda k: (-counts[k], k))
    return {s: 'validation' if root == ordered[1] else 'reserved' if root == ordered[2] else 'train'
            for s, root in roots.items() if root in counts}


def prepare(root, previous=None):
    agents, tasks, observations = {}, [], []
    stages = defaultdict(set)
    controls = Counter()
    with (root / 'events.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('version') != 2:
                continue
            session, agent, event = row['sessionId'], row['agent'], row['event']
            agents[session] = (agent['kind'], agent['id'])
            stages[session, agent['id'], event['toolCallId']].add(event['type'])
            if event['toolName'] == 'task' and agent['kind'] == 'main':
                tasks.append((session, json.dumps(event, ensure_ascii=False)))
            if event['type'] != 'tool_execution_end':
                continue
            trace = ((event.get('result') or {}).get('details') or {}).get('spotlight') or {}
            if trace.get('scoreFree'):
                controls['score_free'] += 1
                continue
            fingerprint = (trace.get('original') or {}).get('heat', '').replace('-', '')
            if trace.get('holdout'):
                controls['holdout'] += 1
            if fingerprint:
                observations.append((session, fingerprint, dict(tool=event['toolName'], agent=agent['kind'],
                                     call=event['toolCallId'], holdout=bool(trace.get('holdout')))))
    roots = families(agents, tasks)
    with (root / 'scores.jsonl').open(encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    for i, row in enumerate(rows):
        request, answers = row['request'], row['reply']['answers']
        if not request['items'] or not answers or request['questions'].keys() != answers.keys() or any(
            len(a['scores']) != len(request['items']) or not all(type(v) in (float, int) and 0 <= v <= 1 for v in a['scores'])
            for a in answers.values()
        ):
            raise ValueError(f'Invalid ranking at row {i + 1}')
    joins = join_requests(rows, observations)
    parts = split(rows, roots)
    if previous:
        with (previous / 'manifest.jsonl').open(encoding='utf8') as prior:
            assigned = {r['family']: r['split'] for r in map(json.loads, prior) if r['family']}
        parts = {session: assigned.get(family, 'reserved') for session, family in roots.items()}
    dominant = Counter(r['request']['questions']['line']['probe'] for r in rows if 'line' in r['request']['questions']).most_common(1)[0][0]
    counts, excluded = Counter(), Counter()
    with (root / 'manifest.jsonl').open('x', encoding='utf8') as out:
        for i, row in enumerate(rows):
            session, req = row['sessionId'], row['request']
            part = parts.get(session)
            if not part:
                reason = 'unknown_family'
            elif req['questions'].get('line', {}).get('probe') != dominant:
                reason = 'other_probe'
            elif len(set(row['reply']['answers']['line']['scores'])) < 2:
                reason = 'constant'
            elif not isinstance(req.get('state'), dict):
                reason = 'missing_state'
            else:
                reason = None
            if reason:
                excluded[reason] += 1
            else:
                counts[part] += 1
            out.write(json.dumps(dict(index=i, family=roots.get(session), split=part, excluded=reason, outcome=joins.get(i))) + '\n')
    print(json.dumps(dict(requests=len(rows), sessions=len(parts), families=len(set(roots.values())), joined=len(joins),
                          stages_complete=sum(len(v) == 3 for v in stages.values()), controls=controls, splits=counts, excluded=excluded)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--previous', type=Path, help='reuse family splits, reserving newly observed families')
    args = parser.parse_args()
    prepare(freeze(Path.home() / '.omp' / 'spotlight-training', args.run), args.previous)
