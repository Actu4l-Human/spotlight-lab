"""Compare two frozen capture prefixes without inferring root sessions or fitting models."""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from offline_data import join_requests
from anchor_audit import reconstruct_read
from objectives import aligned, budget_for, features, lexical, predict, metrics
from rank_eval import normalized


def reason(trace, evidence):
    # Observable blockers only. Absent evidence cannot distinguish journal errors retrospectively.
    original = trace.get('original') or {}
    if trace.get('holdout'):
        return 'holdout'
    if trace.get('gated'):
        return 'gated'
    if trace.get('tool') == 'read':
        return 'read'
    if 'path' in original or 'windows' in original or original.get('start') != 1:
        return 'file_view'
    steps = set(trace.get('steps', []))
    if 'window' not in steps or steps - {'window', 'seen', 'lines'}:
        return 'steps'
    if not evidence:
        return 'missing_evidence'
    if evidence.get('requests') != 1 or evidence.get('failedRequests'):
        return 'request_count_or_failure'
    if original.get('lines', 0) > 5000 or not original.get('map'):
        return 'size_or_map'
    return 'undetermined'


def records(path):
    with path.open('rb') as stream:
        for line in stream:
            yield json.loads(line)


def audit(directory, limits, pilot, diagnostic=None):
    import itertools
    scores = list(itertools.islice(records(directory/'scores.jsonl'), limits[0]))
    observations, aux, roots = [], {}, set()
    for row in itertools.islice(records(directory/'events.jsonl'), limits[1]):
        e = row['event']
        session = row['sessionId']
        if row.get('rootSessionId') or row['agent'].get('rootSessionId'):
            roots.add(session)
        key = session, row['agent']['id'], e['toolCallId']
        result = e.get('result') or e
        proof = e.get('spotlightOriginal') or {}
        if proof.get('candidateAnchors'):
            aux[key] = (proof['candidateAnchors'], result['content'][0]['text'])
        if e['type'] != 'tool_execution_end':
            continue
        trace = (result.get('details') or {}).get('spotlight') or {}
        h = (trace.get('original') or {}).get('heat', '')
        if h.replace('-', '') and not trace.get('scoreFree'):
            anchors, text = aux.get(key, ([], '\n'.join(x['text'] for x in result['content'] if x.get('type') == 'text')))
            observations.append((session, h.replace('-', ''), dict(heat=h, anchors=anchors, text=text, tool=e['toolName'],
                agent=row['agent']['kind'], reason=reason(trace, proof), held=bool(trace.get('holdout')),
                session=session, original=trace.get('original'), out_chars=trace.get('outChars'))))
    joins = join_requests(scores, observations)
    train = [r for r, m in zip(records(pilot/'scores.jsonl'), records(pilot/'manifest.jsonl'), strict=True)
             if not m['excluded'] and m['split'] == 'train']
    seen = {r['sessionId'] for r in train}
    prior = {tuple(map(normalized, r['request']['items'])) for r in train}
    probe = Counter(r['request']['questions']['line']['probe'] for r in train).most_common(1)[0][0]
    counts = Counter()
    cases = []
    read_sessions = defaultdict(set)
    for i, row in enumerate(scores):
        req = row['request']
        if 'line' not in row['reply']['answers']:
            counts['other_probe'] += 1
            continue
        counts['line'] += 1
        if i not in joins:
            counts['unjoined'] += 1
            continue
        event = joins[i]
        items = req['items']
        truth = row['reply']['answers']['line']['scores']
        counts['observer_anchored'] += int(bool(event['anchors']))
        evidence = None
        qualified = True
        if event['reason'] == 'read' and event['tool'] == 'read':
            evidence = reconstruct_read(event['original'], event['text'], items, event['out_chars'])
            label = 'read_' + evidence.confidence
            counts[label] += 1
            counts['read_' + evidence.reason] += 1
            read_sessions[label].add(event['session'])
            if evidence.anchors:
                rendered = event['text'].split('\n')
                positions = {p: j for j, p in enumerate(n+1 for n, ch in enumerate(event['heat']) if ch != '-')}
                offset = event['original']['start'] - 1 if evidence.coordinates == 'absolute' else 0
                pairs = [(rendered[n], positions[pos-offset]) for n, pos in enumerate(event['original']['map'])
                         if type(pos) is int and pos-offset in positions]
                shifted = max(sum(line == items[(j+d) % len(items)] for line, j in pairs) for d in (-1, 1))
                counts[label+'_shift_hits'] += shifted
                counts[label+'_shift_ties_or_worse'] += int(shifted >= len(evidence.anchors))
                for line, j in pairs:
                    if line != items[j]:
                        prefix, marker, _ = line.partition(' …[+')
                        clipped = marker and prefix and items[j].startswith(prefix) and len(items[j]) > len(prefix)
                        counts['mismatch_clip_prefix' if clipped else 'mismatch_unclassified'] += 1
                qualified = evidence.confidence == 'complete' and shifted < len(evidence.anchors)
                if qualified:
                    event['anchors'] = evidence.anchors
                counts['read_proposed'] += evidence.proposed
                counts['read_verified'] += len(evidence.anchors)
                counts['read_' + evidence.coordinates + ('_suffix' if evidence.suffix else '')] += 1
                counts['read_recovered'] += int(qualified and evidence.recovered)
        if evidence and evidence.confidence == 'partial' and diagnostic is not None:
            mapping = aligned(items, truth, {**event, 'anchors': evidence.anchors})
            if mapping:
                lines, ids, _ = mapping
                order = [ids[j] for j in sorted(range(len(items)), key=truth.__getitem__, reverse=True)]
                diagnostic.append(dict(items=lines, orders={'teacher': order}, tool='read', budget=budget_for('read'), intent=''))
        result = aligned(items, truth, event)
        if not result:
            counts['unaligned'] += 1
            continue
        anchored = bool(event['anchors'])
        counts['anchors_verified'] += len(event['anchors'])
        counts['exact'] += int(result[2])
        group = 'anchor' if anchored else 'no_anchor'
        counts[group] += 1
        if not anchored:
            counts['blocker_'+event['reason']] += 1
        tool = event['tool'] if event['tool'] in ('grep','read','bash','eval','glob','edit','write') else 'other'
        for key in (tool, event['agent'], 'held' if event['held'] else 'regular'):
            counts[group+'_'+key] += 1
        if row['sessionId'] in seen or tuple(map(normalized, items)) in prior or req['questions']['line']['probe'] != probe:
            counts['excluded_from_replay'] += 1
            continue
        if tool == 'read' and (not evidence or not qualified or not evidence.anchors):
            if evidence and evidence.confidence == 'partial':
                counts['partial_diagnostic_only'] += 1
            counts['excluded_unverified_read'] += 1
            continue
        cases.append((group, tool, req, truth, result, evidence))
    for key, sessions in read_sessions.items():
        counts[key+'_sessions'] = len(sessions)
    counts['root_sessions_recorded'] = len(roots)
    return counts, cases


def evaluate(cases, models):
    batch, results = [], []
    for group, tool, req, y, (lines, ids, _), evidence in cases:
        x = features(req)
        pred = {'lexical': lexical(req), 'teacher': y}
        for name in ('context', 'pairwise', 'listwise'):
            pred[name] = predict(x, 'context', models[name])
        orders = {k: [ids[i] for i in sorted(range(len(y)), key=v.__getitem__, reverse=True)] for k,v in pred.items()}
        budget = budget_for(tool)
        batch.append(dict(items=lines, orders=orders, tool=tool, budget=budget, intent=req['state'].get('intent') or req['source']))
        results.append(dict(group=group, tool=tool, n=len(y), weights=dict(zip(ids,y)),
            confidence='read_'+evidence.confidence if evidence else None, recovered=evidence and evidence.recovered,
            ndcg={k: metrics(y,v,req['items'],budget)['ndcg10'] for k,v in pred.items()}))
    replay = subprocess.run(['bun',str(Path(__file__).with_name('replay.ts')),'--sizes'], text=True, capture_output=True,
                            input=''.join(json.dumps(c)+'\n' for c in batch), check=True)
    for case, record, line in zip(batch, results, replay.stdout.splitlines(), strict=True):
        cuts = json.loads(line)
        if cuts.keys() != case['orders'].keys():
            continue
        record['cut'] = {}
        top = set(case['orders']['teacher'][:10])
        weights = record['weights']
        for k, cut in cuts.items():
            assert cut['chars'] <= case['budget']
            indices = cut['indices']
            record['cut'][k] = dict(top=len(top.intersection(indices))/len(top), mass=sum(weights[i] for i in indices)/sum(weights.values()), chars=cut['chars'])
    report = {}
    for key in ('anchor','no_anchor','all','grep_anchor','grep_no_anchor','read_complete','read_partial',
                'read_rejected','read_ambiguous','read_recovered'):
        rows = [r for r in results if key in ('all',r['group'],r['tool']+'_'+r['group'],r['confidence'])
                or (key == 'read_recovered' and r['recovered'])]
        cuts = [r for r in rows if 'cut' in r]
        if not rows:
            continue
        summary = dict(n=len(rows), median_items=median(r['n'] for r in rows), cuts=len(cuts))
        for model in rows[0]['ndcg']:
            summary[model] = [round(mean(r['ndcg'][model] for r in rows),4)]
            if cuts:
                summary[model].extend(round(mean(r['cut'][model][metric] for r in cuts),4) for metric in ('top','mass','chars'))
        report[key] = summary
    return report


def clipping_control(cases):
    # Only teacher order; partial calls must not enter the student model benchmark.
    payload = ''.join(json.dumps(dict(case, lineCap=cap))+'\n' for case in cases for cap in (400, 2**30))
    replay = subprocess.run(['bun',str(Path(__file__).with_name('replay.ts')),'--sizes'], text=True,
                            input=payload, capture_output=True, check=True)
    results = [json.loads(line).get('teacher') for line in replay.stdout.splitlines()]
    paired, bypass = [], Counter()
    for case, capped, uncapped in zip(cases, results[::2], results[1::2], strict=True):
        if not capped or not uncapped:
            bypass['both' if not capped and not uncapped else 'uncapped' if capped else 'capped'] += 1
            continue
        top = set(case['orders']['teacher'][:10])
        paired.append([len(top.intersection(cut['indices']))/len(top) for cut in (capped, uncapped)])
    return dict(requests=len(cases), comparable=len(paired), bypass=bypass,
                retention=[mean(values) for values in zip(*paired)],
                improved=sum(b>a for a,b in paired), worse=sum(b<a for a,b in paired))


if __name__ == '__main__':
    base = Path(sys.argv[1])
    pilot = base/'pilot-04'
    previous, _ = audit(base/'external-9f5d5a48-01', (303,8321),pilot)
    diagnostic = []
    current, cases = audit(base/'coverage-01', (760,12257),pilot,diagnostic)
    report = dict(previous=previous,current=current,selection=evaluate(cases,json.loads((pilot/'forward.json').read_text())))
    report['clipping_control'] = clipping_control(diagnostic)
    (base/'coverage-01/complete-only.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))
