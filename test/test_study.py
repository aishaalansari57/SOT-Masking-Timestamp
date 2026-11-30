import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from transformers import VoxtralConfig,VoxtralEncoderConfig,LlamaConfig,VoxtralForConditionalGeneration
from peft import LoraConfig,get_peft_model,PeftModel
from voxstudy.core import target,score,turns,VARIANTS,prompt,summarize
from voxstudy.masking import compose_mask,HistoryMask
from voxstudy.data import plan,render
from voxstudy.run import recover_jsonl

ROW={'utterances':[{'speaker_id':s,'text':t} for s,t in [('a','hello'),('a','new subject'),('b','fine thanks'),('a','goodbye')]]}

class CoreTests(unittest.TestCase):
    def test_targets(self):
        expected={'V0':'hello new subject [CC] fine thanks [CC] goodbye',
            'V1':'hello new subject [CC] fine thanks [CC] goodbye',
            'V2':'[SC1] hello new subject [SC2] fine thanks [SC1] goodbye',
            'V3':'hello new subject goodbye [CC] fine thanks',
            'V4':'[SC1] hello new subject goodbye [SC2] fine thanks'}
        for v,t in expected.items():self.assertEqual(target(ROW,v),t)
        self.assertEqual(len(turns(ROW)),3)
    def test_masked_prompt_identical(self):self.assertEqual(prompt('V0'),prompt('V1'))
    def test_perfect(self):
        for v in VARIANTS:
            s=score(ROW,target(ROW,v),v);self.assertEqual(s['wer'],0);self.assertEqual(s['boundary_count_exact'],1)
    def test_false_pause_change(self):
        s=score(ROW,'hello [CC] new subject [CC] fine thanks [CC] goodbye','V0')
        self.assertEqual(s['false_changes_at_same_speaker_splices'],1);self.assertEqual(s['aligned_same_speaker_splices'],1)
    def test_recurring_error(self):
        s=score(ROW,'[SC1] hello new subject [SC2] fine thanks [SC3] goodbye','V2')
        self.assertEqual(s['matched_word_speaker_errors'],1);self.assertEqual(s['wer'],0)
    def test_group_count_not_change_count(self):
        self.assertEqual(score(ROW,target(ROW,'V3'),'V3')['expected_boundaries'],1)
        self.assertEqual(score(ROW,target(ROW,'V0'),'V0')['expected_boundaries'],2)
    def test_missing_words_coverage(self):
        s=score(ROW,'hello','V0');self.assertGreater(s['deletions'],0);self.assertEqual(s['aligned_same_speaker_splices'],0)
    def test_partial_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.jsonl';p.write_bytes(b'{"id":"a"}\n{"id":')
            self.assertEqual(recover_jsonl(p),[{'id':'a'}]);self.assertEqual(p.read_text(),'{"id":"a"}\n')
    def test_mask_rules(self):
        x=compose_mask(None,torch.arange(8),torch.arange(8),[(2,5)],torch.float32,'cpu')[0,0]
        self.assertEqual(x[3,2],0) # incomplete marker remains visible
        self.assertLess(x[4,2],-1e20);self.assertEqual(x[4,4],0)
        self.assertLess(x[7,4],-1e20);self.assertEqual(x[7,5],0);self.assertEqual(x[7,0],0)
        self.assertLess(x[0,1],-1e20)
    def test_native_mask_preserved(self):
        native=torch.zeros(1,1,8,8);native[:,:,:,0]=-10000
        x=compose_mask(native,torch.arange(8),torch.arange(8),[],torch.float32,'cpu')
        self.assertEqual(float(x[0,0,7,0]),-10000)
    def test_offset_window(self):
        x=compose_mask(None,torch.tensor([10]),torch.arange(7,11),[(8,9)],torch.float32,'cpu',3)[0,0,0]
        self.assertLess(x[0],-1e20);self.assertLess(x[1],-1e20);self.assertEqual(x[2],0);self.assertEqual(x[3],0)
    def test_plan(self):
        sources=[dict(speaker_id=str(s),utterance_id=f'{s}-{i}',num_samples=3*16000,text='hello',audio='x') for s in range(4) for i in range(20)]
        us,gaps=plan(sources,5,random.Random(1986),1,20,30,[.2]*6)
        self.assertEqual(sum(a['speaker_id']!=b['speaker_id'] for a,b in zip(us,us[1:])),5)
        self.assertEqual(len({u['utterance_id'] for u in us}),7)
        self.assertEqual(gaps,[.2]*6)
    def test_matched_render(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);us=[]
            for i,s in enumerate(['a','a','b']):
                sf.write(root/f'{i}.flac',np.full(16000,.01*(i+1)),16000)
                us.append(dict(speaker_id=s,utterance_id=str(i),num_samples=16000,text=f'word{i}',audio=f'{i}.flac'))
            a=render(root,root,us,[0,.05],'a','test','pause_0','pair')
            b=render(root,root,us,[2,.05],'b','test','pause_2','pair')
            self.assertEqual(target(a,'V0'),target(b,'V0'));self.assertEqual(b['duration']-a['duration'],2.)
            wa,_=sf.read(root/a['audio']);wb,_=sf.read(root/b['audio'])
            np.testing.assert_array_equal(wa[:16000],wb[:16000]);np.testing.assert_array_equal(wa[16000:],wb[48000:])

class TinyVoxtralTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(1986)
        a=VoxtralEncoderConfig(hidden_size=16,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,head_dim=8,num_mel_bins=8,max_source_positions=16)
        t=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=128)
        cfg=VoxtralConfig(audio_config=a,text_config=t,audio_token_id=24);cfg._attn_implementation='sdpa'
        return VoxtralForConditionalGeneration(cfg).eval()
    def test_cached_mask_logits(self):
        model=self.model();hook=HistoryMask(model.language_model)
        ids=torch.tensor([[1,24,24,24,24,7,8,9,10,11,12]])
        audio=torch.randn(1,8,32);hook.set_spans([(6,9)])
        with torch.no_grad():
            full=model(input_ids=ids,input_features=audio,use_cache=False).logits
            past=None;pieces=[]
            for i in range(5,ids.shape[1]+1):
                cur=ids[:,:5] if past is None else ids[:,i-1:i]
                hook.set_spans([(6,9)] if i>=9 else [])
                cp=torch.arange(5) if past is None else torch.tensor([i-1])
                kw={'input_features':audio} if past is None else {}
                out=model(input_ids=cur,past_key_values=past,cache_position=cp,attention_mask=torch.ones(1,i),use_cache=True,**kw)
                past=out.past_key_values;pieces.append(out.logits[:,-1:])
            cached=torch.cat(pieces,dim=1)
        torch.testing.assert_close(full[:,4:],cached,atol=2e-5,rtol=2e-5);self.assertGreater(hook.calls,0)
    def test_no_mask_equivalence(self):
        model=self.model();ids=torch.tensor([[1,5,6,7]])
        with torch.no_grad():base=model(input_ids=ids).logits
        hook=HistoryMask(model.language_model)
        with torch.no_grad():masked=model(input_ids=ids).logits
        torch.testing.assert_close(base,masked,atol=1e-6,rtol=1e-6)
    def test_lora_audio_backward_save(self):
        base=self.model();hook=HistoryMask(base.language_model);hook.set_spans([(6,8)])
        c=LoraConfig(r=2,lora_alpha=4,target_modules=r'language_model\.model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))')
        model=get_peft_model(base,c);base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train()
        ids=torch.tensor([[1,24,24,24,24,5,6,7,8,2]]);labels=ids.clone();labels[:,:5]=-100;audio=torch.randn(1,8,32)
        loss=model(input_ids=ids,input_features=audio,labels=labels,use_cache=False).loss;loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if 'lora_' in n))
        self.assertTrue(all(not p.requires_grad for n,p in model.named_parameters() if 'lora_' not in n))
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d);restored=PeftModel.from_pretrained(self.model(),d)
            self.assertTrue((Path(d)/'adapter_model.safetensors').is_file())

if __name__=='__main__':unittest.main()
