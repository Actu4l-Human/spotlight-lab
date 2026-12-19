"""Usage as hybrid.py. Compare reranking depth and cache on the same chronological replay."""
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from hybrid import Encoder, aligned, blend, budget_for, features, lexical, metrics, np, percentile, predict, prepare


class CachedEncoder:
    """One in-memory LRU per frozen encoder/config. Zero capacity disables even within-call dedup."""
    def __init__(self, encoder, capacity):
        self.encoder = encoder
        self.capacity = capacity
        self.entries = OrderedDict()
        self.encoded = self.requested = self.hits = 0

    def __call__(self, query, items):
        texts = [query, *items]
        self.requested += len(texts)
        if not self.capacity:
            vectors = self.encoder.embed(texts)
            self.encoded += len(texts)
        else:
            distinct = dict.fromkeys(texts)
            missing = [t for t in distinct if t not in self.entries]
            self.encoded += len(missing)
            self.hits += len(distinct) - len(missing)
            if missing:
                self.entries.update(zip(missing, self.encoder.embed(missing), strict=True))
            vectors = np.stack([self.entries[t] for t in texts])
            for t in texts:
                self.entries.move_to_end(t)
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return vectors[1:] @ vectors[0]


def reorder(base, items, query, depth, scorer):
    order = sorted(range(len(base)), key=base.__getitem__, reverse=True)
    if not depth:
        return order
    shortlist = order[:depth]
    sims = scorer(query, [items[i] for i in shortlist])
    values = .8 * base[shortlist] + .2 * percentile(sims)
    return [shortlist[i] for i in sorted(range(len(shortlist)), key=values.__getitem__, reverse=True)] + order[depth:]


def run(pilot, external, prior, directory, output):
    cases, screen, excluded = prepare(pilot, external, prior)
    model = json.loads((pilot/'forward.json').read_text())
    encoder = Encoder(directory)
    encoder(cases[0][1])
    output.mkdir(mode=0o700, exist_ok=False)
    conditions = [(0, 0)] + [(k, cap) for k in (16, 32, 64, 128, sys.maxsize) for cap in (0, 8192)]
    caches = {key: CachedEncoder(encoder, key[1]) for key in conditions}
    results, batch = [], []
    for n, (index, req, truth, event, period) in enumerate(cases):
        items = req['items']
        tool = event.get('tool', 'unknown')
        budget = budget_for(tool)
        query = req['state'].get('intent') or req['source']
        start = perf_counter_ns()
        x = features(req)
        base = blend(items, lexical(req), predict(x, 'context', model['context']), predict(x, 'context', model['pairwise']))
        stage1 = perf_counter_ns() - start
        orders = {'teacher': sorted(range(len(items)), key=truth.__getitem__, reverse=True)}
        record = dict(index=index, period=period, anchored=bool(event.get('anchors')), results={})
        # Rotate execution order, but never use later requests to prefill any cache.
        shift = n % len(conditions)
        for depth, capacity in conditions[shift:] + conditions[:shift]:
            scorer = caches[depth, capacity]
            key = ('all' if depth == sys.maxsize else str(depth)) + ('-lru' if capacity else '')
            start = perf_counter_ns()
            order = reorder(base, items, query, depth, scorer)
            ms = (perf_counter_ns() - start + stage1) / 1e6
            orders[key] = order
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(len(order), 0, -1)
            record['results'][key] = dict(ms=ms, ndcg=metrics(truth, ranks.tolist(), items, budget)['ndcg10'])
        results.append(record)
        mapping = aligned(items, truth, event)
        if mapping:
            rows, ids, _ = mapping
            mapped = {k: [ids[j] for j in order] for k, order in orders.items()}
            batch.append((record, dict(zip(ids, truth)), dict(items=rows, orders=mapped, tool=tool, budget=budget, intent=query)))
    proc = subprocess.run(['bun', str(Path(__file__).with_name('replay.ts')), '--sizes'], text=True, capture_output=True, check=True,
                          input=''.join(json.dumps(case)+'\n' for _, _, case in batch))
    for (record, weights, case), line in zip(batch, proc.stdout.splitlines(), strict=True):
        cuts = json.loads(line)
        if cuts.keys() != case['orders'].keys():
            continue
        top = set(case['orders']['teacher'][:10])
        for key, data in record['results'].items():
            shown = set(cuts[key]['indices'])
            data.update(top=len(top & shown)/len(top), mass=sum(weights[i] for i in shown)/sum(weights.values()), chars=cuts[key]['chars'])
            assert data['chars'] <= case['budget']
    report = dict(screen=screen, excluded=excluded, n=len(results), aligned=len(batch), models={})
    for (depth, cap), cache in caches.items():
        key = ('all' if depth == sys.maxsize else str(depth)) + ('-lru' if cap else '')
        scores = [r['results'][key] for r in results]
        cuts = [r for r in scores if 'top' in r]
        report['models'][key] = dict(n=len(cuts), encoded=cache.encoded, requested=cache.requested, prior_hits=cache.hits,
            ndcg=round(mean(r['ndcg'] for r in scores), 5), latency=np.percentile([r['ms'] for r in scores],[50,95]).round(2).tolist(),
            **{k: round(mean(r[k] for r in cuts),5) for k in ('top','mass','chars')})
    (output/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results), encoding='utf8')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    root, external, prior, directory, output = map(Path, sys.argv[1:])
    run(root/'pilot-04', root/external, root/prior, directory, root/output)
