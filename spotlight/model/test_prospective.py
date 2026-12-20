import tempfile
import unittest
from pathlib import Path
from prospective import summarize, exclusion, seal, load


class ProtocolTests(unittest.TestCase):
    def test_overlap_and_unidentified_cases_are_quarantined(self):
        old = {'task': {'a'}, 'repo': {'x'}, 'session': {'s'}, 'items': {'i'}}
        fresh = dict(task='b', repo='y', session='t', items='j')
        self.assertIsNone(exclusion(fresh, old))
        for key in old:
            self.assertEqual(exclusion({**fresh, key: next(iter(old[key]))}, old), key)
            self.assertEqual(exclusion({**fresh, key: None}, old), 'unidentified')

    def test_task_mean_and_paired_counts(self):
        rows = [dict(task='a', qwen=1, ridge=0)] * 3 + [dict(task='b', qwen=0, ridge=1)]
        result = summarize(rows)
        self.assertEqual(result['request_delta'], .5)
        self.assertEqual(result['task_delta'], 0)
        self.assertEqual(result['wins_ties_losses'], [3,0,1])
        self.assertIsNone(result['task_interval'])
        self.assertEqual(summarize([dict(task=str(i), qwen=.5, ridge=.25) for i in range(10)])['task_interval'], [.25,.25])

    def test_changed_or_replaced_lock_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'weights.json'
            seal(path, {'ridge':[1]})
            self.assertEqual(load(path)['ridge'], [1])
            with self.assertRaises(FileExistsError):
                seal(path,{})
            path.write_text('{}')
            with self.assertRaises(ValueError):
                load(path)
