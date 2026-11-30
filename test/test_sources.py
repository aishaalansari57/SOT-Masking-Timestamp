import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from voxstudy.data import index, check_sources, SOURCE_SUBSETS
from voxstudy.core import read_jsonl, write_jsonl

class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'raw';self.out=Path(self.tmp.name)/'sources';self.files=[]
        for n,subset in enumerate(SOURCE_SUBSETS.values(),1):
            folder=self.root/subset/str(n)/'1';folder.mkdir(parents=True)
            uid=f'{n}-1-0000';audio=folder/f'{uid}.flac';trans=folder/f'{n}-1.trans.txt'
            sf.write(audio,np.zeros(160,dtype=np.float32),16000);trans.write_text(uid+' HELLO WORLD\n')
            self.files.append((audio,trans,uid))
    def run_index(self,partial=True):
        with contextlib.redirect_stdout(io.StringIO()):return index(self.root,self.out,allow_partial=partial)
    def test_partial_explicit(self):
        self.run_index();self.assertEqual(len(check_sources(self.out)['train']),1)
        self.assertTrue((self.out/'source_audit.json').exists())
    def test_incomplete_default_no_publish(self):
        with self.assertRaisesRegex(ValueError,'expected 28,539'):self.run_index(False)
        self.assertFalse(self.out.exists())
    def test_complete_inventory_path(self):
        with patch('voxstudy.data.EXPECTED_SOURCE_COUNTS',{'train':1,'dev':1,'test':1}):self.run_index(False)
        self.assertTrue((self.out/'test.jsonl').exists())
    def test_empty_transcript(self):
        a,t,uid=self.files[2];t.write_text(uid+'   \n')
        with self.assertRaisesRegex(ValueError,'transcript'):self.run_index()
        self.assertFalse(self.out.exists())
    def test_blank_line(self):
        a,t,uid=self.files[0];t.write_text('\n')
        with self.assertRaisesRegex(ValueError,'transcript'):self.run_index()
    def test_zero_length(self):
        from types import SimpleNamespace
        with patch('voxstudy.data.sf.info',return_value=SimpleNamespace(samplerate=16000,channels=1,frames=0)):
            with self.assertRaisesRegex(ValueError,'Zero-length'):self.run_index()
    def test_empty_audio_file(self):
        self.files[0][0].write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'Unreadable audio'):self.run_index()
    def test_missing_audio(self):
        self.files[0][0].unlink()
        with self.assertRaisesRegex(FileNotFoundError,'Missing audio'):self.run_index()
    def test_orphan_audio(self):
        a,t,uid=self.files[0];sf.write(a.parent/'1-1-0001.flac',np.zeros(160),16000)
        with self.assertRaisesRegex(ValueError,'no transcript'):self.run_index()
    def test_bad_manifest_content(self):
        self.run_index();p=self.out/'train.jsonl';original=read_jsonl(p)
        for key,value in [('text',' '),('num_samples',0),('num_samples',-1),('num_samples',True)]:
            rows=[dict(original[0],**{key:value})];write_jsonl(p,rows)
            with self.assertRaises(ValueError):check_sources(self.out)
        write_jsonl(p,original)
    def test_existing_unchanged_on_failure(self):
        self.run_index();before={p.name:p.read_bytes() for p in self.out.iterdir()}
        a,t,uid=self.files[2];t.write_text(uid+' CHANGED TEXT\n')
        with self.assertRaisesRegex(ValueError,'differs'):self.run_index()
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.out.iterdir()})
if __name__=='__main__':unittest.main()
