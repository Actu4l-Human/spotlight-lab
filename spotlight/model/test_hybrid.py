import unittest
import numpy as np
from hybrid import blend, pool, percentile, classify


class HybridTests(unittest.TestCase):
    def test_equal_scores_no_artificial_position_bias(self):
        np.testing.assert_allclose(percentile([2, 2, 1]), [.75, .75, 0])
        np.testing.assert_allclose(percentile([1]), [.5])

    def test_padding_never_influences_embedding(self):
        vectors = np.array([[[1., 0], [0, 1], [100, 0]]])
        actual = pool(vectors, np.array([[1, 1, 0]]))
        np.testing.assert_allclose(actual, [[2**-.5, 2**-.5]])

    def test_cost_is_tiebreaker_not_primary_signal(self):
        items = ['a'*300, 'b', 'c']
        self.assertGreater(blend(items, [1, 0, 0], [1, 0, 0], [1, 0, 0])[0], .8)
        scores = blend(items, [1]*3, [1]*3, [1]*3)
        self.assertGreater(scores[1], scores[0])

    def test_fresh_sessions_in_old_families_are_not_independent(self):
        self.assertEqual(classify('child', {'child': 'main'}, {'main'}, False, False), 'known-family')
        self.assertEqual(classify('child', {}, set(), False, False), 'unresolved')
        self.assertEqual(classify('new', {'new': 'new'}, set(), True, False), 'known-task')
        self.assertEqual(classify('new', {'new': 'new'}, set(), False, False), 'candidate')
