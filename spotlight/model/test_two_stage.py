import unittest
import numpy as np
from two_stage import CachedEncoder, reorder


class Fake:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return np.array([[1., 0.] if t == 'x' else [0., 1.] for t in texts])


class TwoStageTests(unittest.TestCase):
    def test_order_and_query_are_preserved_across_hits_and_eviction(self):
        encoder = Fake()
        cache = CachedEncoder(encoder, 2)
        np.testing.assert_equal(cache('x', ['y', 'x', 'x']), [0., 1., 1.])
        np.testing.assert_equal(cache('y', ['x', 'y']), [0., 1.])
        self.assertEqual(encoder.calls, [['x', 'y']])
        cache('x', ['z'])
        cache('x', ['y'])
        self.assertEqual(encoder.calls[-1], ['y'])
        self.assertEqual(len(cache.entries), 2)

    def test_shortlist_never_promotes_an_unscored_row(self):
        base = np.array([.2, .82, .81, .80])
        order = reorder(base, ['a','b','c','d'], 'query', 2, lambda q, xs: np.array([0., 1.]))
        self.assertEqual(order, [2, 1, 3, 0])
        self.assertEqual(reorder(base, [], '', 0, None), [1, 2, 3, 0])
