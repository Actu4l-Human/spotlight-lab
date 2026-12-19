"""Compare fixed hybrid rules on development captures without updating model weights.

Usage: python hybrid.py EXPERIMENTS_DIR EXTERNAL_SNAPSHOT PRIOR_SNAPSHOT MODEL_DIR OUTPUT_DIR
MODEL_DIR contains a local all-MiniLM-L6-v2 quantized ONNX model and tokenizer.
Requires onnxruntime and tokenizers for the experiment, not for unit tests.
"""
import json
import os
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from objectives import aligned, predict, features, lexical, metrics, np, budget_for
from offline_data import families, join_requests
from rank_eval import normalized


def percentile(values):
    n = len(values)
    if n < 2:
        return np.full(n, .5)
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return ((counts.cumsum() - (counts + 1) / 2) / (n - 1))[indices]


def blend(items, lexical_scores, context, pairwise):
    # Fixed before replay. Structural features and position are already in the two learned heads.
    cost = [len(item.encode('utf-16-le')) // 2 for item in items]
    return (.40 * percentile(lexical_scores) + .35 * percentile(context) +
            .20 * percentile(pairwise) + .05 * (1 - percentile(cost)))


def pool(hidden, mask):
    weighted = (hidden * mask[:, :, None].astype(hidden.dtype)).sum(axis=1)
    return weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-9)


class Encoder:
    def __init__(self, directory):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        model = directory / 'model.onnx'
        if sha256(model.read_bytes()).hexdigest() != 'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21':
            raise ValueError('Expected pinned all-MiniLM-L6-v2 AVX2 model')
        self.tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])

    def __call__(self, req):
        embeddings = self.embed([req['state'].get('intent') or req['source'], *req['items']])
        return embeddings[1:] @ embeddings[0]

    def embed(self, text):
        order = sorted(range(len(text)), key=lambda i: len(text[i]))
        vectors = []
        for i in range(0, len(order), 64):
            encoded = self.tokenizer.encode_batch([text[j] for j in order[i:i+64]])
            ids = np.array([x.ids for x in encoded], dtype=np.int64)
            mask = np.array([x.attention_mask for x in encoded], dtype=np.int64)
            hidden = self.session.run(None, {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)})[0]
            vectors.append(pool(hidden, mask))
        return np.concatenate(vectors)[np.argsort(order)]


def classify(session, roots, seen, known_task, known_list):
    if session in seen or roots.get(session) in seen:
        return 'known-family'
    if session not in roots:
        return 'unresolved'
    if known_task:
        return 'known-task'
    return 'reused-list' if known_list else 'candidate'


def records(folder, name):
    with (folder / name).open(encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def prepare(pilot, external, prior):
    for folder in (external, prior):
        origin = json.loads((folder/'origin.json').read_text())
        for name, meta in origin['files'].items():
            if sha256((folder/name).read_bytes()).hexdigest() != meta['sha256']:
                raise ValueError('Capture checksum mismatch')
    for name in ('scores.jsonl', 'events.jsonl'):
        if not (external/name).read_bytes().startswith((prior/name).read_bytes()):
            raise ValueError('Snapshots do not share a prefix')
    old = list(records(pilot, 'scores.jsonl'))
    probe = Counter(r['request']['questions']['line']['probe'] for r, m in zip(old, records(pilot, 'manifest.jsonl'), strict=True)
                    if m['split'] == 'train' and not m['excluded']).most_common(1)[0][0]
    previous = list(records(prior, 'scores.jsonl'))
    historical = {r['sessionId'] for r in records(pilot, 'events.jsonl')} | {r['sessionId'] for r in old}
    seen = historical | {r['sessionId'] for r in records(prior, 'events.jsonl')} | {r['sessionId'] for r in previous}
    tasks = {normalized(r['request']['state']['task']) for r in old + previous}
    lists = {tuple(map(normalized, r['request']['items'])) for r in old}
    prior_lists = {tuple(map(normalized, r['request']['items'])) for r in previous}
    agents, links, observed = {}, [], []
    for row in records(external, 'events.jsonl'):
        e, k, a = row['event'], row['sessionId'], row['agent']
        agents[k] = a['kind'], a['id']
        if e['toolName'] == 'task' and a['kind'] == 'main':
            links.append((k, json.dumps(e, ensure_ascii=False)))
        if e['type'] != 'tool_execution_end':
            continue
        result = e.get('result') or {}
        trace = (result.get('details') or {}).get('spotlight') or {}
        h = (trace.get('original') or {}).get('heat', '')
        if h and not trace.get('scoreFree'):
            observed.append((k, h.replace('-', ''), dict(heat=h, tool=e['toolName'],
                anchors=e.get('spotlightOriginal', {}).get('candidateAnchors', []),
                text='\n'.join(x['text'] for x in result.get('content', []) if x['type'] == 'text'))))
    roots = families(agents, links)
    scores = list(records(external, 'scores.jsonl'))
    joins = join_requests(scores, observed)
    screening, excluded, cases = Counter(), Counter(), []
    for i, r in enumerate(scores):
        session, req = r['sessionId'], r['request']
        items = tuple(map(normalized, req['items']))
        if i >= len(previous):
            kind = classify(session, roots, seen, normalized(req['state']['task']) in tasks, items in lists or items in prior_lists)
            screening[kind] += 1
            if kind == 'candidate':
                continue  # Reserve potentially independent families for a separate repository audit.
        if (items in lists or req['questions'].get('line', {}).get('probe') != probe or
                session in historical or roots.get(session) in historical):
            excluded['overlap_or_probe'] += 1
            continue
        truth = r['reply']['answers']['line']['scores']
        if len(truth) != len(items) or not all(0 <= x <= 1 for x in truth) or len(set(truth)) < 2:
            excluded['invalid_or_flat'] += 1
            continue
        cases.append((i, req, truth, joins.get(i, {}), 'earlier' if i < len(previous) else 'delta'))
    return cases, screening, excluded


def run(pilot, external, prior, directory, output):
    cases, screening, excluded = prepare(pilot, external, prior)
    print('fresh family screening', screening, 'exclusions', excluded, 'cases', len(cases), flush=True)
    encoder = Encoder(directory)
    models = json.loads((pilot/'forward.json').read_text())
    encoder(cases[0][1])
    batch, stats, elapsed = [], [], []
    for index, req, truth, event, period in cases:
        items = req['items']
        tool = event.get('tool', 'unknown')
        budget = budget_for(tool)
        x = features(req)
        context = predict(x, 'context', models['context'])
        pair = predict(x, 'context', models['pairwise'])
        lex = lexical(req)
        hybrid = blend(items, lex, context, pair)
        start = perf_counter_ns()
        semantic = encoder(req)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        preds = dict(lexical=lex, context=context, pairwise=pair, hybrid=hybrid, semantic=semantic,
                     combined=.8*hybrid + .2*percentile(semantic), teacher=truth)
        record = dict(index=index, period=period, anchored=bool(event.get('anchors')),
                      rank={k: metrics(truth, list(v), items, budget) for k,v in preds.items()})
        stats.append(record)
        mapping = aligned(items, truth, event)
        if mapping is None:
            continue
        lines, ids, exact = mapping
        record['exact'] = exact
        orders = {m: [ids[j] for j in sorted(range(len(items)), key=v.__getitem__, reverse=True)] for m,v in preds.items()}
        batch.append((record, dict(zip(ids, truth)), dict(items=lines, orders=orders, tool=tool,
                      budget=budget, intent=req['state'].get('intent') or req['source'])))
    proc = subprocess.run(['bun', str(Path(__file__).with_name('replay.ts')), '--sizes'], check=True, capture_output=True,
                          input=''.join(json.dumps(case)+'\n' for _,_,case in batch), text=True)
    for (record, weights, case), line in zip(batch, proc.stdout.splitlines(), strict=True):
        cuts = json.loads(line)
        if cuts.keys() != case['orders'].keys():
            continue
        top = set(case['orders']['teacher'][:10])
        record['cut'] = {}
        for m, cut in cuts.items():
            if cut['chars'] > case['budget']:
                raise ValueError('Budget exceeded')
            shown = set(cut['indices'])
            record['cut'][m] = dict(top=len(top & shown)/len(top), mass=sum(weights[i] for i in shown)/sum(weights.values()), chars=cut['chars'])
    output.mkdir(mode=0o700, exist_ok=False)
    (output/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in stats), encoding='utf8')
    report = dict(screen=screening, excluded=excluded, semantic_ms=np.percentile(elapsed, [50,95]).round(2).tolist())
    for period in ['earlier','delta','anchored','all']:
        rows = [r for r in stats if period == 'all' or r['period'] == period or (period == 'anchored' and r['anchored'])]
        cuts = [r for r in rows if 'cut' in r]
        if not cuts:
            continue
        report[period] = dict(n=len(rows), cuts=len(cuts), exact=sum(r.get('exact', False) for r in rows),
            models={m: [round(mean(r[stage][m][metric] for r in population),5) for stage,metric,population in
                        [('rank','ndcg10',rows),('cut','top',cuts),('cut','mass',cuts),('cut','chars',cuts)]] for m in rows[0]['rank']})
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    root, external, prior, directory, output = map(Path, sys.argv[1:])
    run(root/'pilot-04', root/external, root/prior, directory, root/output)
