import unittest
import random
from collections import Counter
import numpy as np
from voxstudy.data import rng_for,sample_gaps,make_schedule,plan,gap_diagnostics

class RandomizationTests(unittest.TestCase):
    def test_schedule_exact_changes_and_random_positions(self):
        schedules=set();repeat_positions=set()
        for i in range(150):
            s=make_schedule(4,3,['a','b','c'],rng_for(1986,i))
            self.assertEqual(len(s),8)
            self.assertEqual(sum(a!=b for a,b in zip(s,s[1:])),4)
            self.assertEqual(set(s),{'a','b','c'})
            schedules.add(tuple(s));repeat_positions.update(j for j in range(1,len(s)) if s[j]==s[j-1])
        self.assertGreater(len(schedules),80)
        self.assertEqual(repeat_positions,set(range(1,8)))
    def test_reproducible_but_seed_changes(self):
        self.assertEqual(sample_gaps(20,rng_for(1,'gaps')),sample_gaps(20,rng_for(1,'gaps')))
        self.assertNotEqual(sample_gaps(20,rng_for(1,'gaps')),sample_gaps(20,rng_for(2,'gaps')))
    def test_same_gap_law_on_both_labels(self):
        records=[]
        for i in range(4000):
            s=make_schedule(4,3,['a','b','c'],rng_for(1986,i,'speaker'))
            g=sample_gaps(len(s)-1,rng_for(1986,i,'gap'))
            records.append({'condition':'same_speaker','utterances':[{'speaker_id':x} for x in s],'gaps_seconds':g})
        d=gap_diagnostics(records)
        self.assertLess(abs(d['same']['mean']-d['change']['mean']),.025)
        self.assertLess(abs(d['same']['zero_fraction']-d['change']['zero_fraction']),.025)
        self.assertLess(abs(d['raw_gap_auc']-.5),.03)
        self.assertGreater(d['same']['quantiles'][-1],.49)
        self.assertGreater(d['change']['quantiles'][-1],.49)
    def test_gaps_are_not_resampled_when_selecting_audio(self):
        sources=[dict(speaker_id=str(s),utterance_id=f'{s}-{i}',num_samples=int(3*16000),text='hello',audio='x') for s in range(5) for i in range(30)]
        gaps=[.12,.9,0.,.4,.6,.1]
        us,returned=plan(sources,5,random.Random(1986),1,20,30,gaps)
        self.assertEqual(returned,gaps)
        self.assertEqual(sum(a['speaker_id']!=b['speaker_id'] for a,b in zip(us,us[1:])),5)
    def test_repetitions_are_not_tied_to_even_odd_index(self):
        extras=[rng_for(1986,'train',2,'mixed',i,'structure').randint(0,3) for i in range(200)]
        self.assertEqual(set(extras[::2]),{0,1,2,3})
        self.assertEqual(set(extras[1::2]),{0,1,2,3})
    def test_selected_pair_error(self):
        from voxstudy.core import score
        row={'utterances':[{'speaker_id':'a','text':'hello'},{'speaker_id':'a','text':'there'},{'speaker_id':'b','text':'yes'}], 'paired_boundary_index':0}
        self.assertEqual(score(row,'hello [CC] there [CC] yes','V0')['paired_boundary_errors'],1)
        row['paired_boundary_index']=1
        self.assertEqual(score(row,'hello there yes','V0')['paired_boundary_errors'],1)
        self.assertEqual(score(row,'hello there [CC] yes','V0')['paired_boundary_errors'],0)
    def test_gap_draw_does_not_read_identity_rng(self):
        g=sample_gaps(10,rng_for(1986,'gaps'))
        identities=rng_for(1986,'structure')
        for _ in range(1000):identities.random()
        self.assertEqual(g,sample_gaps(10,rng_for(1986,'gaps')))
if __name__=='__main__':unittest.main()
