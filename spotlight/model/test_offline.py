import json
import tempfile
import unittest
from pathlib import Path

from offline_data import families, freeze, heat, snapshot, split, join_requests
from offline import features, fit, predict
from objectives import aligned, train_objectives, np


class OfflineTests(unittest.TestCase):
    def test_alignment_preserves_duplicate_positions_and_rejects_mismatched_heat(self):
        items = ['same', 'same', 'other']
        scores = [1, 0, .5]
        self.assertEqual(aligned(items, scores, {'heat': '9-05', 'text': 'same\n \nsame\nother'}),
                         (['same', ' ', 'same', 'other'], [0, 2, 3], True))
        self.assertEqual(aligned(items, scores, {'heat': '9-05'})[1:], ([0, 2, 3], False))
        self.assertIsNone(aligned(items, scores, {'heat': '0-95'}))
        self.assertIsNone(aligned(items, scores, {'heat': '9-05', 'text': 'other', 'anchors': [[0, 0]]}))

    def test_objectives_learn_later_item_preference(self):
        req = {'source': 'test', 'items': ['a', 'b', 'c'], 'state': {}, 'questions': {'line': {'probe': 'pick'}}}
        x = features(req)
        for weights in train_objectives([x], [np.array([0., .2, 1.])]).values():
            pred = predict(x, 'context', weights)
            self.assertEqual(pred.index(max(pred)), 2)
    def test_snapshot_excludes_partial_tail_and_never_replaces_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scores'
            path.write_bytes(b'{"id":1}\n{"id":')
            saved = Path(tmp) / 'saved'
            snapshot(path, saved, path.stat().st_size)
            self.assertEqual(saved.read_bytes(), b'{"id":1}\n')
            with self.assertRaises(FileExistsError):
                snapshot(path, saved, 1)

    def test_independently_named_file_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ('scores-a', 'train-b'):
                (directory / f'spotlight-{name}.jsonl').write_text('{}\n', encoding='utf8')
            path = freeze(directory, 'sample')
            self.assertEqual((path / 'events.jsonl').read_text(), '{}\n')

    def test_sibling_sessions_and_ambiguous_parents(self):
        agents = {'a': ('main', 'Main'), 'b': ('main', 'Main'), 'c': ('sub', 'worker1'), 'd': ('sub', 'worker2')}
        roots = families(agents, [('a', '{"ids":["worker1","worker2"]}'), ('b', '["worker2", "worker10"]')])
        self.assertEqual(roots['c'], 'a')
        self.assertNotIn('d', roots)
        rows = [{'sessionId': s} for s in 'aacbbef']
        parts = split(rows, {**roots, 'e': 'e', 'f': 'f'})
        self.assertEqual(parts['a'], parts['c'])
        self.assertEqual(set(parts.values()), {'train', 'validation', 'reserved'})

    def test_join_needs_unique_fingerprint_in_both_directions(self):
        self.assertEqual(heat([1, 0, 0.5]), '905')
        rows = [{'sessionId': 'a', 'reply': {'answers': {'line': {'scores': [1, 0, 0.5]}}}}]
        obs = [('a', '905', {'tool': 'grep'}), ('b', '905', {'tool': 'read'})]
        self.assertEqual(join_requests(rows, obs), {0: {'tool': 'grep'}})
        self.assertEqual(join_requests(rows + rows, obs), {})
        self.assertEqual(join_requests(rows, obs + obs), {})

    def test_ablations_and_model_reload(self):
        request = {'source': 'read test', 'state': {'task': 'retry', 'intent': 'timeout'},
                   'questions': {'line': {'probe': 'which'}}, 'items': ['timeout', 'retry', 'none']}
        x = features(request)
        y = features({**request, 'state': {**request['state'], 'task': 'none'}})
        models = fit([x], [[1, 0.2, 0.1]])
        for name in ('trigram', 'intent'):
            self.assertEqual(predict(x, name, models[name]), predict(y, name, models[name]))
        self.assertGreater(predict(x, 'intent', models['intent'])[0], predict(x, 'intent', models['intent'])[2])
        self.assertEqual(predict(x, 'context', models['context']), predict(x, 'context', json.loads(json.dumps(models['context']))))
