import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prospective import evaluate, load, screen, seal, signatures, valid_scores
from offline_data import heat


class GateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ('smol', 'qwen'):
            (self.root/name).mkdir()
            for f in ('model.safetensors', 'tokenizer.json'):
                (self.root/name/f).write_bytes(b'fixture')
        seal(self.root/'lock.json', dict(protocol=2, signatures=signatures(self.root),
             previous=dict(session=[], repo=[], items=[], task=[]), qwen=[1.], ridge=[1.]))
        # Replace only the expensive pretrained model interfaces, not screening or selector replay.
        encoder = patch('prospective.Attention').start()
        self.addCleanup(patch.stopall)
        encoder.return_value.encode.return_value = ([1], [], 0)

    def population(self, tasks=10, repos=3, requests=10, change=None):
        with (self.root/'scores').open('w') as scores, (self.root/'events').open('w') as events:
            for i in range(tasks*requests):
                task = i // requests
                label = chr(65+task)+chr(65+i%requests)
                items = [f'{label} text {j} '+('abc '*35) for j in range(32)]
                y = [j/31 for j in range(32)]
                row = dict(sessionId=label, request=dict(items=items,source='bash',state={'intent':'text'},questions={'line':{'probe':'pick'}}), reply={'answers':{'line':{'scores':y}}})
                event = dict(type='tool_execution_end',toolName='bash',capture=dict(taskId=str(task),repoId=str(task%repos)),
                             spotlightOriginal={'candidateAnchors':[[0,0]]},result={'content':[{'type':'text','text':'\n'.join(items)}],
                             'details':{'spotlight':{'original':{'heat':heat(y)}}}})
                if change:
                    change(i,row,event)
                scores.write(json.dumps(row)+'\n')
                events.write(json.dumps(dict(sessionId=label,event=event))+'\n')
        return screen(self.root,self.root,self.root)

    def test_provisional_boundaries(self):
        self.assertFalse(self.population(tasks=9))
        self.assertFalse(self.population(repos=2))
        self.assertFalse(self.population(requests=9))
        self.assertEqual(len(self.population()),100)
        self.assertEqual(len(self.population(requests=13)),120)

    def test_conflicting_task_and_cross_task_duplicates(self):
        def conflict(i,row,event):
            if i==0:
                event['capture']['repoId']='other'
        self.assertFalse(self.population(requests=11,change=conflict))
        def duplicate(i,row,event):
            if i==10:
                items=[x.replace('BA','AA') for x in row['request']['items']]
                row['request']['items']=items
                event['result']['content'][0]['text']='\n'.join(items)
        self.assertFalse(self.population(tasks=11,change=duplicate))

    def test_invalid_labels(self):
        for scores in ([1,1],[1],[True,0],[None,1],[0,1.1],[0,float('nan')],[-1,1],None):
            self.assertFalse(valid_scores(scores,2))
        self.assertTrue(valid_scores([0,.5],2))
        def malformed(i,row,event):
            if i==0:
                row['reply']['answers']['line']['scores']=[None,1]
        self.assertFalse(self.population(change=malformed))

    def test_signature_refusal(self):
        for asset in ['model.safetensors','tokenizer.json']:
            f=self.root/'smol'/asset
            f.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'signatures'):
                screen(self.root,self.root,self.root)
            f.write_bytes(b'fixture')
        with patch('prospective.signatures',return_value={**signatures(self.root),'attention.py':'modified'}):
            with self.assertRaisesRegex(ValueError,'signatures'):
                screen(self.root,self.root,self.root)

    def test_native_selector_and_single_use(self):
        import numpy as np
        def short(i,row,event):
            if i==0:
                items=[f'short {j}' for j in range(32)]
                row['request']['items']=items
                event['result']['content'][0]['text']='\n'.join(items)
        self.population(change=short)
        with patch('prospective.extract',return_value=({'contrast':np.arange(32.).reshape(-1,1)},0)), patch('prospective.predict',return_value=list(reversed(range(32)))):
            evaluate(self.root,self.root,self.root)
        report=load(self.root/'summary.json')
        self.assertEqual(report['ndcg']['wins_ties_losses'],[100,0,0])
        self.assertEqual(report['retention']['n'],99)
        self.assertFalse(report['minimum_cuts_met'])
        self.assertEqual(len(load(self.root/'pairs.json')),100)
        with self.assertRaises(FileExistsError):
            evaluate(self.root,self.root,self.root)
