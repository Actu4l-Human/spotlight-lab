import json
import tempfile
import unittest
from pathlib import Path
from coverage_eval import audit, reason


class CoverageTests(unittest.TestCase):
    def test_holdout_takes_priority_over_file_read(self):
        self.assertEqual(reason({'tool': 'read', 'holdout': True}, {}), 'holdout')
        self.assertEqual(reason({'tool': 'read'}, {}), 'read')

    def test_unique_match_and_exclusion_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            score = {'sessionId': 's', 'request': {'items': ['alpha', 'beta'], 'questions': {'line': {'probe': 'probe'}}},
                     'reply': {'answers': {'line': {'scores': [0, 1]}}}}
            event = {'agent': {'kind': 'sub', 'id': 'child'}, 'sessionId': 's', 'event': {
                'type': 'tool_execution_end', 'toolName': 'read', 'toolCallId': 'id',
                'result': {'content': [{'type': 'text', 'text': 'alpha\nbeta'}],
                           'details': {'spotlight': {'tool': 'read', 'original': {'heat': '09'}}}}}}
            for file, data in [('scores', score), ('manifest', {'split':'train','excluded':None}), ('events',event)]:
                (path/f'{file}.jsonl').write_text(json.dumps(data)+'\n',encoding='utf8')
            counts, cases = audit(path, (1,1), path)
            self.assertEqual(counts['blocker_read'], 1)
            self.assertEqual(counts['excluded_from_replay'], 1)
            self.assertEqual(cases, [])
