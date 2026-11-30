import unittest
from voxstudy.core import output_format_errors, score, summarize, target
ROW={'utterances':[{'speaker_id':'a','text':'hello there'},{'speaker_id':'b','text':'good morning'}]}
class FormatTests(unittest.TestCase):
    def test_valid_targets(self):
        row={'utterances':ROW['utterances']+[{'speaker_id':'a','text':'thanks'}]}
        for v in ('V0','V1','V2','V3','V4'):self.assertEqual(output_format_errors(target(row,v),v),[])
    def test_invalid_count_correct(self):
        for t in ('[CC] hello there good morning','hello there good morning [CC]','... [CC] hello there good morning'):
            m=score(ROW,t,'V0')
            self.assertEqual((m['boundary_count_exact'],m['format_valid'],m['boundary_count_exact_valid_format'],m['wer']),(1,0,0,0))
    def test_repeated(self):
        row={'utterances':ROW['utterances']+[{'speaker_id':'a','text':'thanks'}]}
        m=score(row,'hello there [CC] [CC] good morning thanks','V1')
        self.assertEqual((m['boundary_count_exact'],m['boundary_count_exact_valid_format']),(1,0))
    def test_unknown_and_empty(self):
        for t in ('','...','hello [CC','hello ]','[Speaker1] hello','[SC1] hello'):
            self.assertTrue(output_format_errors(t,'V0'),t)
    def test_sc(self):
        for t in ('[SC2] hello','[SC1] hello [SC3] fine','[SC0] hello','[SC01] hello','[SC1] hello [SC1] fine','hello [SC1] fine','[SC1] hello [CC] fine','[SC1]'):
            self.assertTrue(output_format_errors(t,'V2'),t)
        t='[SC1] hello [SC2] fine [SC1] thanks'
        self.assertFalse(output_format_errors(t,'V2'));self.assertTrue(output_format_errors(t,'V4'))
    def test_misplaced(self):
        m=score(ROW,'hello [CC] there good morning','V0')
        self.assertEqual((m['format_valid'],m['boundary_count_exact_valid_format']),(1,1))
        self.assertEqual((m['boundary_tp'],m['boundary_fp'],m['boundary_fn']),(0,1,1))
        s=summarize([{'metrics':m}],1)
        self.assertEqual((s['boundary_precision'],s['boundary_recall'],s['boundary_alignment_coverage']),(0,0,1))
    def test_denominator(self):
        s=summarize([{'metrics':score(ROW,t,'V0')} for t in ('hello there [CC] good morning','[CC] hello there good morning')],2)
        self.assertEqual((s['boundary_count_accuracy'],s['format_validity_rate'],s['boundary_count_accuracy_valid_format']),(1,.5,.5))
    def test_legacy_and_baseline(self):
        self.assertIsNone(summarize([{'metrics':score(ROW,'hello','P0')}],1)['format_validity_rate'])
        m=score(ROW,target(ROW,'V0'),'V0');del m['format_valid'];del m['boundary_count_exact_valid_format']
        self.assertIsNone(summarize([{'metrics':m}],1)['boundary_count_accuracy_valid_format'])
    def test_offline_rescore(self):
        import tempfile
        from pathlib import Path
        from voxstudy.core import write_json, write_jsonl, sha, read_jsonl
        from voxstudy.rescore import rescore
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);study=base/'study';source=base/'old';output=base/'fixed'
            row=dict(ROW,id='r1',condition='alternating',changes=1,pair_id='r1')
            write_jsonl(study/'manifest.jsonl',[row])
            write_json(study/'data_lock.json',{'manifests':{'manifest.jsonl':sha(study/'manifest.jsonl')}})
            write_json(source/'config.json',{'ids':['r1'],'variant':'V0','code_fingerprint':'original','data_lock_sha256':sha(study/'data_lock.json')})
            write_jsonl(source/'predictions.jsonl',[dict(id='r1',condition='alternating',changes=1,pair_id='r1',reference=target(row,'V0'),raw='[CC] hello there good morning',stop_reason='eos',metrics={'old':1})])
            before=(source/'predictions.jsonl').read_bytes()
            out=rescore(study,source,output)
            self.assertEqual(out['boundary_count_accuracy'],1)
            self.assertEqual(out['boundary_count_accuracy_valid_format'],0)
            self.assertEqual((source/'predictions.jsonl').read_bytes(),before)
            self.assertIn('leading_separator',read_jsonl(output/'predictions.jsonl')[0]['format_errors'])
            with self.assertRaises(FileExistsError):rescore(study,source,output)
if __name__=='__main__':unittest.main()
