import math
import unittest

from rank_eval import leakage, metrics


class RankingMetricsTests(unittest.TestCase):
    def test_ndcg_uses_linear_gain_and_top_ten_cutoff(self):
        truth = [1.0] + [0.0] * 9 + [0.5]
        prediction = [1.0] + [0.5] * 9 + [0.0]
        result = metrics(truth, prediction, [str(i) for i in range(11)], 100)
        self.assertAlmostEqual(result["ndcg10"], 1.0 / (1.0 + 0.5 / math.log2(3)))
        self.assertEqual(result["overlap10"], 0.9)

    def test_ranking_ties_use_first_position_except_average_ranks_for_spearman(self):
        result = metrics([0.9, 0.9, 0.3], [1.0, 0.0, 1.0], ["a", "b", "c"], 2)
        self.assertAlmostEqual(result["spearman"], -0.5)
        self.assertEqual(result["top1"], 1.0)
        self.assertEqual(result["overlap10"], 1.0)
        self.assertEqual(result["recall_budget"], 1.0)

    def test_budget_skips_oversize_items_and_counts_newlines(self):
        result = metrics(
            [1.0, 0.9, 0.8, 0.1], [1.0, 0.8, 0.2, 0.9], ["too long", "aa", "b", "c"], 5
        )
        # Teacher retains aa and b, student retains c and aa (both fill the budget).
        self.assertEqual(result["recall_budget"], 0.5)
        self.assertEqual(result["top1"], 1.0)

    def test_budget_uses_utf16_code_units_like_spotlight(self):
        result = metrics([1.0, 0.0], [0.0, 1.0], ["a", "😀"], 2)
        self.assertEqual(result["recall_budget"], 1.0)

    def test_budget_tracks_positions_even_when_item_text_is_identical(self):
        result = metrics([1.0, 0.0], [0.0, 1.0], ["a", "a"], 2)
        self.assertEqual(result["recall_budget"], 0.0)
        self.assertEqual(result["top1"], 0.0)

    def test_empty_request_has_no_ranking_signal(self):
        self.assertEqual(
            metrics([], [], [], 100),
            dict(spearman=0.0, ndcg10=0.0, top1=0.0, overlap10=0.0, recall_budget=0.0),
        )

    def test_no_relevant_gain_or_fitting_items_has_zero_ndcg_and_recall(self):
        for budget in (-1, 0, 1):
            with self.subTest(budget=budget):
                self.assertEqual(
                    metrics([0.0], [1.0], ["x"], budget),
                    dict(spearman=0.0, ndcg10=0.0, top1=1.0, overlap10=1.0, recall_budget=0.0),
                )

    def test_scores_and_items_must_align(self):
        for prediction, items in (([], ["a"]), ([1.0], [])):
            with self.subTest(prediction=prediction, items=items), self.assertRaises(ValueError):
                metrics([1.0], prediction, items, 10)


class LeakageTests(unittest.TestCase):
    def test_exact_and_normalized_only_are_disjoint_shares_of_test_occurrences(self):
        train = ["Row 123: Ready", "row 42: ready", "Another line", "Another line"]
        test = ["Row 123: Ready", "Row 123: Ready", "\tROW 99:\n ready  ", "row 8: Ready!", "Unseen"]
        self.assertEqual(leakage(train, test), {"exact": 0.4, "near_duplicate": 0.2})

    def test_empty_inputs_have_no_observed_overlap(self):
        for train, test in (([], []), (["same"], []), ([], ["same"])):
            with self.subTest(train=train, test=test):
                self.assertEqual(leakage(train, test), {"exact": 0.0, "near_duplicate": 0.0})
