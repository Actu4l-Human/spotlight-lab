"""Small CPU listwise scorer using shared hashed word embeddings and request context."""

import math
import re
from collections.abc import Callable
from contextlib import contextmanager
from itertools import islice
from os import PathLike
from typing import NamedTuple
from zlib import crc32

import numpy as np
import torch
from torch import nn

_SEED = 42
_BUCKETS = 4096
_EMBEDDING = 12
_FIELDS = 6  # source, probe, intent, task, said, commands
_STRUCTURE = 8
_BATCH_ITEMS = 2048
_VERSION = 1
_WORDS = re.compile(r'[^\W_]+')


class _Features(NamedTuple):
    item_ids: torch.Tensor
    item_offsets: torch.Tensor
    context_ids: torch.Tensor
    context_offsets: torch.Tensor
    dense: torch.Tensor
    group: torch.Tensor


def _words(text, limit):
    words = (m.group() for m in _WORDS.finditer(text.lower()))
    return dict.fromkeys(islice((w for w in words if len(w) <= 64), limit))


def _add_bag(words, ids, offsets):
    ids.extend(crc32(w.encode('utf8', 'surrogatepass')) % _BUCKETS for w in words)
    offsets.append(len(ids))


def _features(requests):
    sizes = [len(req['items']) for req in requests]
    dense = np.empty((sum(sizes), _STRUCTURE + _FIELDS), dtype=np.float32)
    item_ids, item_offsets, context_ids, context_offsets = [], [0], [], [0]
    row = 0
    for req, n in zip(requests, sizes, strict=True):
        state = req['state']
        context = [req['source'], req['questions']['line']['probe'], state.get('intent') or '',
                   state.get('task') or '', state.get('said') or '', ' '.join(state.get('commands') or [])]
        queries = [_words(text[:4096], 96).keys() for text in context]
        for terms in queries:
            _add_bag(terms, context_ids, context_offsets)
        for i, item in enumerate(req['items']):
            text = item[:1024]
            stripped = text.lstrip()
            words = _words(text, 32).keys()
            _add_bag(words, item_ids, item_offsets)
            scale = math.sqrt(max(1, len(words)))
            dense[row] = (i / max(1, n - 1), i == 0, i == n - 1, math.log1p(n) / 10,
                          math.log1p(len(item)) / 8, min(16, len(text) - len(stripped)) / 16,
                          not stripped, bool(stripped and not stripped[0].isalnum()),
                          *(len(q & words) / scale for q in queries))
            row += 1
    return _Features(torch.tensor(item_ids, dtype=torch.long, device='cpu'),
                     torch.tensor(item_offsets, dtype=torch.long, device='cpu'),
                     torch.tensor(context_ids, dtype=torch.long, device='cpu'),
                     torch.tensor(context_offsets, dtype=torch.long, device='cpu'),
                     torch.from_numpy(dense),
                     torch.from_numpy(np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)))


class _Reranker(nn.Module):
    def __init__(self):
        super().__init__()
        cpu = dict(device='cpu', dtype=torch.float32)
        self.words = nn.EmbeddingBag(_BUCKETS, _EMBEDDING, mode='mean', include_last_offset=True, **cpu)
        self.context = nn.Sequential(nn.Linear(_FIELDS * _EMBEDDING, 24, **cpu), nn.Tanh(),
                                     nn.Linear(24, _EMBEDDING, **cpu), nn.Tanh())
        self.field_gates = nn.Linear(_EMBEDDING, _FIELDS, **cpu)
        self.score = nn.Sequential(nn.Linear(_STRUCTURE + 3 * _FIELDS + 3 * _EMBEDDING, 32, **cpu),
                                   nn.SiLU(), nn.Linear(32, 1, **cpu))

    def forward(self, x):
        item = self.words(x.item_ids, x.item_offsets)
        fields = self.words(x.context_ids, x.context_offsets).reshape(-1, _FIELDS, _EMBEDDING)
        context = self.context(fields.flatten(1))
        g = x.group
        affinity = torch.bmm(fields[g], item.unsqueeze(-1)).squeeze(-1) / math.sqrt(_EMBEDDING)
        overlap = x.dense[:, _STRUCTURE:]
        gated = overlap * (1 + self.field_gates(context)[g])
        context = context[g]
        return self.score(torch.cat((x.dense, gated, affinity, item, context, item * context), dim=1)).squeeze(1)


def _new_model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_SEED)
        return _Reranker()


@contextmanager
def _training_threads():
    # Tiny dense layers and many batches do better without large intra-op pools.
    previous = torch.get_num_threads()
    if previous > 1:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if previous > 1:
            torch.set_num_threads(previous)


def _target(scores, n):
    y = np.asarray(scores, dtype=np.float64)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError('Expected one finite teacher score per item')
    if not n:
        return y.astype(np.float32)
    weights = np.exp((y - y.max()) / .15)
    return (weights / weights.sum()).astype(np.float32)


def _batches(requests, labels, rng):
    if len(requests) != len(labels):
        raise ValueError('Expected one label array per request')
    groups = []
    for i in rng.permutation(len(requests)):
        req = requests[i]
        target = _target(labels[i], len(req['items']))
        if target.size:
            groups.append((req, target))
    batch, size = [], 0
    for group in groups:
        n = group[1].size
        if batch and size + n > _BATCH_ITEMS:
            yield _pack(batch)
            batch, size = [], 0
        batch.append(group)
        size += n
    if batch:
        yield _pack(batch)


def _pack(batch):
    requests, targets = zip(*batch)
    return _features(requests), torch.from_numpy(np.concatenate(targets)), len(requests)


def _listwise(logits, target, group, n):
    # One softmax per complete request, including groups larger than the batch budget.
    with torch.no_grad():
        shift = logits.new_full((n,), -torch.inf).scatter_reduce_(0, group, logits, 'amax')
    shifted = logits - shift[group]
    totals = logits.new_zeros(n).scatter_add_(0, group, shifted.exp())
    return (totals.log().sum() - (target * shifted).sum()) / n


def train_neural(requests: list[dict], labels: list[np.ndarray],
                 path: str | PathLike[str]) -> Callable[[dict], list[float]]:
    """Fit on complete request rankings, save weights, and return a reloaded scorer."""
    rng = np.random.default_rng(_SEED)
    batches = list(_batches(requests, labels, rng))
    if not batches:
        raise ValueError('Expected at least one nonempty request')
    with _training_threads():
        model = _new_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
        for _ in range(max(8, math.ceil(80 / len(batches)))):
            for i in rng.permutation(len(batches)):
                x, target, count = batches[i]
                optimizer.zero_grad(set_to_none=True)
                _listwise(model(x), target, x.group, count).backward()
                optimizer.step()
        torch.save({'version': _VERSION, 'weights': model.state_dict()}, path)
    return load_neural(path)


def load_neural(path: str | PathLike[str]) -> Callable[[dict], list[float]]:
    """Load a CPU predictor. Scores are ranking logits in the original item order."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['version'] != _VERSION:
        raise ValueError('Unsupported neural checkpoint version')
    model = _new_model()
    model.load_state_dict(checkpoint['weights'])
    model.eval()

    @torch.inference_mode()
    def predict(req):
        if not req['items']:
            return []
        return model(_features([req])).tolist()

    return predict
