import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from neural import load_neural, train_neural


def request(items, **state):
    return {
        'items': list(items),
        'source': 'read sample',
        'questions': {'line': {'probe': 'choose the useful line'}},
        'state': state,
    }


class NeuralTests(unittest.TestCase):
    def test_ranking_can_switch_between_task_and_said_based_on_intent_and_command(self):
        requests, labels = [], []
        scenarios = [
            ('review', 'ordinary', 'task'),
            ('review', 'override', 'said'),
            ('repair', 'ordinary', 'said'),
            ('repair', 'override', 'task'),
        ]
        for task, said in [('granite', 'willow'), ('willow', 'granite')]:
            for items in [[task, said], [said, task]]:
                for intent, command, use in scenarios:
                    req = request(items, task=task, said=said, intent=intent, commands=[command])
                    requests.append(req)
                    labels.append(np.array([item == req['state'][use] for item in items], dtype=float))
        with tempfile.TemporaryDirectory() as tmp:
            predict = train_neural(requests, labels, Path(tmp) / 'rank.pt')
            for intent, command, use in scenarios:
                with self.subTest(intent=intent, command=command):
                    req = request(['agate', 'aspen'], task='agate', said='aspen', intent=intent, commands=[command])
                    scores = predict(req)
                    winner = 0 if use == 'task' else 1
                    self.assertGreater(scores[winner], scores[1 - winner])

    def test_checkpoint_reloads_and_training_ignores_ambient_randomness(self):
        req = request(['retry', 'timeout'], task='retry', intent='inspect')
        labels = [np.array([1., 0.])]
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            path = Path(tmp) / 'rank.pt'
            scores = train_neural([req], labels, path)(req)
            self.assertGreater(scores[0], scores[1])
            torch.rand(32)
            self.assertEqual(load_neural(path)(req), scores)
            self.assertEqual(train_neural([req], labels, Path(tmp) / 'second.pt')(req), scores)

    def test_whole_request_keeps_a_preference_beyond_the_small_batch_size(self):
        req = request(['noise'] * 2300 + ['needle'] + ['noise'] * 200, intent='needle', task='')
        labels = [np.zeros(len(req['items']))]
        labels[0][2300] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            predict = train_neural([req], labels, Path(tmp) / 'rank.pt')
            scores = predict(request(['noise'] * 11000 + ['needle'] + ['noise'] * 999, intent='needle', task=''))
            self.assertEqual(len(scores), 12000)
            self.assertTrue(all(math.isfinite(score) for score in scores))
            self.assertEqual(scores.index(max(scores)), 11000)
            self.assertEqual(predict(request([], intent='needle', task='')), [])

    def test_rejects_unaligned_or_nonfinite_teacher_scores(self):
        req = request(['retry', 'timeout'], task='retry', intent='inspect')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rank.pt'
            for labels in [[], [np.array([1.])], [np.array([1., np.nan])]]:
                with self.subTest(labels=labels), self.assertRaises(ValueError):
                    train_neural([req], labels, path)
