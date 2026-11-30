import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,MagicMock
from voxstudy.core import target,score,summarize,prompt,write_json,write_jsonl
from voxstudy.compare import compare,MATCH_FIELDS
from voxstudy.run import evaluate

ROW=dict(id='x',pair_id='x',condition='same_speaker',changes=2,audio='x.flac',utterances=[
    dict(speaker_id='a',text='hello'),dict(speaker_id='a',text='new subject'),
    dict(speaker_id='b',text='fine'),dict(speaker_id='a',text='goodbye')])

def pred(variant):
    return dict(id='x',pair_id='x',condition='same_speaker',changes=2,
        reference=target(ROW,variant),raw=target(ROW,variant),stop_reason='eos',metrics=score(ROW,target(ROW,variant),variant))

class BaselineTests(unittest.TestCase):
    def test_plain_reference(self):
        for v in ['P0','P1']:self.assertEqual(target(ROW,v),'hello new subject fine goodbye')
        self.assertIsNone(prompt('P0'));self.assertNotIn('[CC]',prompt('P1'))
    def test_no_fake_speaker_metrics(self):
        result=summarize([pred('P0')],1)
        self.assertEqual(result['wer'],0);self.assertIsNone(result['boundary_count_accuracy'])
        self.assertIsNone(result['matched_word_speaker_error'])
        self.assertIsNone(result['false_change_rate_at_same_speaker_splices'])
    def test_plain_and_sot_same_lexical_scoring(self):
        self.assertEqual(score(ROW,'hello new subject fine goodbye','P0')['wer'],score(ROW,target(ROW,'V0'),'V0')['wer'])
    def write_run(self,folder,v,changes=None):
        cfg={k:'same' for k in MATCH_FIELDS};cfg.update(ids=['x'],pretrained=v=='P0',input_mode=v,history_mask=v=='V1')
        if changes:cfg.update(changes)
        write_json(folder/'config.json',cfg);write_jsonl(folder/'predictions.jsonl',[pred(v)])
    def test_comparison_complete_and_missing_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.write_run(root/'p','P0');self.write_run(root/'v','V0')
            r=compare([f'P0={root}/p',f'V0={root}/v'],root/'out')
            self.assertIsNone(r['P0']['main_test']['boundary_count_accuracy']);self.assertEqual(r['V0']['main_test']['boundary_count_accuracy'],1)
            self.assertTrue((root/'out/comparison.csv').exists())
    def test_comparison_rejects_budget_difference(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.write_run(root/'p','P0');self.write_run(root/'v','V0',{'max_new_tokens':4000})
            with self.assertRaisesRegex(ValueError,'max_new_tokens'):compare([f'P0={root}/p',f'V0={root}/v'],root/'out')
    def test_comparison_rejects_partial(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.write_run(root/'p','P0',{'ids':['x','missing']});self.write_run(root/'v','V0')
            with self.assertRaisesRegex(ValueError,'incomplete'):compare([f'P0={root}/p',f'V0={root}/v'],root/'out')
    def test_pretrained_v1_does_not_mask(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write_json(root/'data_lock.json',{})
            a=SimpleNamespace(study=str(root),split='test',condition=None,limit=None,run=str(root/'run'),
                output=str(root/'out'),pretrained=True,revision='main',variant='V1',max_new_tokens=64,cache=None)
            with patch('voxstudy.run.load_study',return_value=[ROW]),patch('voxstudy.run.HfApi') as api,\
                 patch('voxstudy.run.Runtime') as runtime,patch('voxstudy.run.eval_rows',return_value=[pred('V1')]):
                api.return_value.model_info.return_value.sha='fixed'
                evaluate(a)
                self.assertFalse(runtime.call_args.kwargs['mask_history'])
            self.assertFalse(json.loads((root/'out/config.json').read_text())['history_mask'])
if __name__=='__main__':unittest.main()
