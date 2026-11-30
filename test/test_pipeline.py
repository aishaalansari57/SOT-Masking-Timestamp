import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import soundfile as sf
import torch
from voxstudy.data import index,prepare,load_study
from voxstudy.run import save_checkpoint,checkpoint
from voxstudy.core import target

class PipelineTests(unittest.TestCase):
    def test_small_complete_dataset_and_relocation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';study=root/'study';sources=root/'sources'
            for split,subset,offset in [('train','train-clean-100',0),('dev','dev-clean',10),('test','test-clean',20)]:
                for s in range(offset+1,offset+4):
                    folder=raw/subset/str(s)/'1';folder.mkdir(parents=True)
                    lines=[]
                    for i,duration in enumerate([.7,1.,1.3,1.6,2.,2.4,3.,4.,5.,6.,7.,8.,9.,10.,11.]*4):
                        uid=f'{s}-1-{i:04d}';sf.write(folder/(uid+'.flac'),np.zeros(round(duration*16000),np.float32),16000)
                        lines.append(uid+' natural words from this speaker')
                    (folder/f'{s}-1.trans.txt').write_text('\n'.join(lines))
            args=SimpleNamespace(study=str(study),sources=str(sources),librispeech_root=str(raw),seed=1986,
                train_per_c=2,dev_per_c=1,test_per_c=3,pause_per_c=1)
            with contextlib.redirect_stdout(io.StringIO()):index(raw,sources,allow_partial=True);prepare(args)
            rows=load_study(study,verify_audio=True)
            self.assertEqual(len(rows),68)
            self.assertEqual(len(load_study(study,'train')),8)
            self.assertEqual(len(load_study(study,'dev')),4)
            self.assertEqual(len(load_study(study,'test')),56)
            for c in range(2,10):
                self.assertEqual(sum(r['split']=='test' and r['changes']==c and not r['condition'].startswith('pause_') for r in rows),3)
            paired={}
            for r in rows:
                self.assertLessEqual(r['duration'],30.0001)
                if r['condition'].startswith('pause_'):paired.setdefault(r['pair_id'],[]).append(r)
            self.assertEqual(len(paired),8)
            self.assertEqual({r['paired_boundary_type'] for group in paired.values() for r in group},{'same','change'})
            for group in paired.values():
                self.assertEqual(len(group),4)
                self.assertEqual(len({target(r,'V2') for r in group}),1)
                self.assertAlmostEqual(max(r['duration'] for r in group)-min(r['duration'] for r in group),5.)
            # Data is portable and training does not need the original source JSONLs.
            relocated=root/'moved';study.rename(relocated)
            self.assertEqual(len(load_study(relocated)),68)
            # Completed locks are not silently re-created over modified manifests.
            manifest=next((relocated/'manifests').glob('*.jsonl'))
            manifest.write_text(manifest.read_text()+'\n')
            with self.assertRaises(ValueError):load_study(relocated)
    def test_checkpoint_retention_and_corruption(self):
        class Adapter:
            def save_pretrained(self,path):
                Path(path).mkdir();(Path(path)/'adapter.bin').write_bytes(b'unit-test')
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);model=torch.nn.Linear(2,2);opt=torch.optim.AdamW(model.parameters());sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
            rt=SimpleNamespace(model=Adapter())
            for epoch,best in [(1,1),(2,1),(3,3)]:
                state=dict(epoch=epoch,best_epoch=best)
                save_checkpoint(run,rt,opt,sched,state)
                self.assertEqual(checkpoint(run,'last').name,f'epoch-{epoch:03d}')
            self.assertEqual([p.name for p in (run/'checkpoints').iterdir()],['epoch-003'])
            payload=torch.load(checkpoint(run,'last')/'training.pt',weights_only=False)
            self.assertEqual(payload['state']['epoch'],3)
            (checkpoint(run,'last')/'adapter'/'adapter.bin').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):checkpoint(run,'last')
if __name__=='__main__':unittest.main()
