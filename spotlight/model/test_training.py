import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

import crossenc
import train


def request(key, size):
    return [
        dict(request=key, position=i, n=size, probe="probe", source="source", kind="synthetic",
             item="repeated line", score=(i + 1) / size)
        for i in range(size)
    ]


class RidgeTests(unittest.TestCase):
    def test_holdout_keeps_complete_requests_even_with_repeated_content(self):
        rows = [row for key in range(5) for row in request(key, key + 2)]
        random.Random(12).shuffle(rows)
        train_groups, test_groups = train.split_requests(rows, 0.4, seed=17)
        self.assertEqual((len(train_groups), len(test_groups)), (3, 2))
        train_ids = {row["request"] for group in train_groups for row in group}
        test_ids = {row["request"] for group in test_groups for row in group}
        self.assertEqual(train_ids & test_ids, set())
        self.assertEqual(train_ids | test_ids, set(range(5)))
        for group in train_groups + test_groups:
            self.assertEqual([row["position"] for row in group], list(range(group[0]["n"])))
        self.assertEqual(train.split_requests(rows[::-1], 0.4, seed=17), (train_groups, test_groups))

    def test_split_rejects_missing_or_duplicate_positions(self):
        group = request(0, 3)
        for incomplete in (group[1:], [group[0], group[0], group[2]]):
            with self.subTest(incomplete=incomplete), self.assertRaisesRegex(ValueError, "request 0"):
                train.split_requests(incomplete + request(1, 2), 0.5)

    def test_split_rejects_invalid_teacher_scores(self):
        for score in (float("nan"), float("inf"), -0.01, 1.01):
            group = request(0, 2)
            group[0]["score"] = score
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "request 0.*score"):
                train.split_requests(group + request(1, 2), 0.5)

    def test_holdout_rejects_insufficient_requests_and_invalid_fractions(self):
        with self.assertRaisesRegex(ValueError, "at least two requests"):
            train.split_requests(request(0, 2), 0.5)
        rows = request(0, 2) + request(1, 2)
        for fraction in (0, 1, -0.1, float("nan")):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "holdout"):
                train.split_requests(rows, fraction)
        for fraction in (0.001, 0.999):
            left, right = train.split_requests(rows, fraction)
            self.assertEqual((len(left), len(right)), (1, 1))

    def test_single_sgd_step_learns_both_text_and_structural_features(self):
        row = dict(probe="", source="", kind="", item="x", position=0, n=1, score=1.0)
        weights = train.fit([row], lam=0.0, epochs=1, lr=0.09)
        # From zero weights, an L2-normalized gradient fits lr * label on that same row.
        self.assertAlmostEqual(train.predict(weights, row), 0.09)
        self.assertTrue(all(index >= 0 for index in weights))


class CrossEncoderTests(unittest.TestCase):
    def test_tokenizer_versioned_vector_is_process_stable_and_never_uses_pad(self):
        command = [
            sys.executable, "-B", "-c",
            "import json, crossenc; print(json.dumps(crossenc.tokenize('AbÉa😀Z_')))",
        ]
        for seed in ("13", "37"):
            result = subprocess.check_output(
                command, cwd=Path(__file__).parent, env=dict(os.environ, PYTHONHASHSEED=seed),
            )
            self.assertEqual(json.loads(result), [1907, 3842, 3314, 3491, 2031])
        self.assertEqual(crossenc.tokenize("É"), [2476])
        self.assertEqual(crossenc.tokenize(""), [])
        tokens = crossenc.tokenize(" ".join(map(str, range(20_000))))
        self.assertTrue(all(1 <= token < 4096 for token in tokens))

    def test_request_batches_do_not_split_oversized_requests_or_drop_pairs(self):
        groups = [request(9, 2), request(3, 4), request(5, 2), request(1, 3)]
        rows = [row for group in groups for row in group]
        batches = list(crossenc.request_batches(groups, batch_size=3, rng=random.Random(0)))
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(rows))))
        seen = set()
        pairs = 0
        for batch in batches:
            ids = {rows[i]["request"] for i in batch}
            self.assertEqual(ids & seen, set())
            self.assertTrue(len(batch) <= 3 or len(ids) == 1)
            seen.update(ids)
            pairs += sum(rows[i]["request"] == rows[j]["request"] for i in batch for j in batch if i < j)
        self.assertEqual(pairs, 11)

    def test_pairwise_orders_only_untied_items_in_the_same_request(self):
        reference = torch.tensor([1.0, 0.0, 0.0, 1.0])
        ids = torch.tensor([5, 5, 5, 9])
        good = torch.tensor([0.2, 0.0, 0.0, -10.0], requires_grad=True)
        bad = torch.tensor([0.0, 0.2, 0.2, 10.0])
        loss = crossenc.pairwise_loss(good, reference, ids)
        self.assertLess(loss.item(), crossenc.pairwise_loss(bad, reference, ids).item())
        loss.backward()
        self.assertLess(good.grad[0].item(), 0)
        self.assertEqual(good.grad[3].item(), 0)
        tied = torch.tensor([0.2, -0.1], requires_grad=True)
        zero = crossenc.pairwise_loss(tied, torch.tensor([0.5, 0.5]), torch.tensor([4, 4]))
        zero.backward()
        self.assertEqual(tied.grad.tolist(), [0.0, 0.0])

    def test_checkpoint_scores_round_trip_and_rejects_incompatible_metadata(self):
        model = crossenc.Encoder().eval()
        ids = torch.tensor([crossenc.encode("test", "s", "some item", "")])
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory, torch.inference_mode():
            path = Path(directory) / "model.pt"
            crossenc.save_checkpoint(model, path)
            restored = crossenc.load_checkpoint(path)
            self.assertFalse(restored.training)
            torch.testing.assert_close(restored(ids, ids != 0), model(ids, ids != 0))

            checkpoint = torch.load(path, weights_only=True)
            state = checkpoint["state"]
            for case, change, message in (
                ("tokenizer", {"tokenizer_version": "other"}, "tokenizer"),
                ("vocabulary", {"vocab": 3}, "vocab"),
                ("missing keys", {"state": {}}, "state"),
                ("nonfinite", {"state": {**state, "head.2.bias": torch.tensor([float("nan")])}}, "state"),
                ("dtype", {"state": {**state, "head.2.bias": torch.tensor([42])}}, "state"),
                ("shape", {"state": {**state, "head.2.bias": torch.zeros(2)}}, "state"),
            ):
                with self.subTest(case=case):
                    torch.save(dict(checkpoint, **change), path)
                    with self.assertRaisesRegex(ValueError, message):
                        crossenc.load_checkpoint(path)
            del checkpoint["tokenizer_version"]
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                crossenc.load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
