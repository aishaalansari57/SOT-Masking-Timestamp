"""Pinned Voxtral runtime: frozen base + language-decoder LoRA, batch size one."""
import json
import time
from pathlib import Path
import torch
from transformers import AutoProcessor,VoxtralForConditionalGeneration
from peft import LoraConfig,get_peft_model,PeftModel
from .core import VARIANTS,BASELINES,prompt,target
from .masking import HistoryMask,spans_from_text_tokens

MODEL='mistralai/Voxtral-Mini-3B-2507'

def device_inputs(inputs,device):
    return {k:v.to(device=device,dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in inputs.items() if torch.is_tensor(v)}

class Runtime:
    def __init__(self,variant,revision,cache_dir=None,adapter=None,train=False,rank=16,require_cuda=True,mask_history=None):
        self.variant=variant
        if variant in BASELINES and (train or adapter):raise ValueError("P0/P1 are evaluation-only, unadapted baselines.")
        if require_cuda and not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for the full Voxtral checkpoint.')
        if require_cuda and not torch.cuda.is_bf16_supported():raise RuntimeError('This study uses bf16; use a compatible GPU.')
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor=AutoProcessor.from_pretrained(MODEL,revision=revision,cache_dir=cache_dir)
        base=VoxtralForConditionalGeneration.from_pretrained(MODEL,revision=revision,cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True).to(self.device)
        self.context_limit=min(32768,base.config.text_config.max_position_embeddings)
        self.eos=self.processor.tokenizer.eos_token_id
        if self.eos is None:raise ValueError('Tokenizer has no EOS ID.')
        use_mask=VARIANTS.get(variant,{}).get('mask',False) if mask_history is None else mask_history
        self.hook=HistoryMask(base.language_model) if use_mask else None
        if adapter:
            self.model=PeftModel.from_pretrained(base,str(adapter),is_trainable=train)
        elif train:
            config=LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=0.,bias='none',
                target_modules=r'language_model\.model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))')
            self.model=get_peft_model(base,config)
        else:self.model=base
        if train:
            # Checkpoint only the language model. Frozen audio encoder stays without gradients.
            base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            self.model.train()
            names=[n for n,p in self.model.named_parameters() if p.requires_grad]
            if not names or any('lora_' not in n or 'language_model' not in n for n in names):raise ValueError('Unexpected trainable parameters')
            print('Trainable adapter parameters:',sum(p.numel() for p in self.model.parameters() if p.requires_grad),flush=True)
        else:self.model.eval()
    def messages(self,audio,answer=None):
        msgs=[{'role':'user','content':[{'type':'audio','path':str(audio)},{'type':'text','text':prompt(self.variant)}]}]
        if answer is not None:msgs.append({'role':'assistant','content':answer})
        return msgs
    def encode(self,audio):
        if self.variant=='P0':
            x=self.processor.apply_transcription_request(language='en',audio=str(audio),model_id=MODEL,return_tensors='pt')
        else:
            x=self.processor.apply_chat_template(self.messages(audio),tokenize=True,return_dict=True,return_tensors='pt')
        if 'input_features' not in x or x['input_ids'].shape[0]!=1:raise ValueError('Audio processor did not return expected single-example inputs.')
        # Only keys accepted by Voxtral.forward; keep audio features and native padding mask.
        return device_inputs({k:v for k,v in x.items() if k in ['input_ids','input_features','attention_mask']},self.device)
    def target_ids(self,text):
        ids=self.processor.tokenizer.encode(text,add_special_tokens=False)
        return ids+[self.eos]
    def validate_template(self,audio,row):
        pre=self.encode(audio);answer=target(row,self.variant)
        if self.variant=='P0':
            return {'mode':'native_transcription','language':'en','prompt_tokens':pre['input_ids'].shape[1],
                    'audio_feature_shape':list(pre['input_features'].shape)}
        full=self.processor.apply_chat_template(self.messages(audio,answer),tokenize=True,return_dict=True,return_tensors='pt',continue_final_message=True)
        expected=pre['input_ids'][0].tolist()+self.target_ids(answer)
        if full['input_ids'][0].tolist()!=expected:
            raise RuntimeError('Assistant template differs from prompt + target + EOS. Stop: update encoding before training.')
        return {'prompt_tokens':pre['input_ids'].shape[1],'target_tokens':len(self.target_ids(answer)),
                'cc_token_ids':self.processor.tokenizer.encode('[CC]',add_special_tokens=False)}
    def loss(self,audio,row):
        x=self.encode(audio);plen=x['input_ids'].shape[1];ids=self.target_ids(target(row,self.variant))
        y=torch.tensor([ids],device=self.device);allids=torch.cat([x['input_ids'],y],dim=1)
        if allids.shape[1]>self.context_limit:raise ValueError('Training sequence exceeds native study context limit; no truncation.')
        x['input_ids']=allids;x['attention_mask']=torch.ones_like(allids)
        labels=allids.clone();labels[:,:plen]=-100
        if self.hook:self.hook.set_spans(spans_from_text_tokens(self.processor.tokenizer,ids,plen))
        out=self.model(**x,labels=labels,use_cache=False)
        return out.loss
    @torch.inference_mode()
    def infer(self,audio,max_new_tokens=2048,progress=False):
        x=self.encode(audio);prefix=x['input_ids'];plen=prefix.shape[1]
        if plen+max_new_tokens>self.context_limit:raise ValueError('Prompt + generation budget exceeds context limit; no truncation.')
        generated=[];past=None;cur=prefix;start=time.perf_counter();spans=[];last_hits=-1
        for step in range(max_new_tokens):
            if self.hook:
                text=self.processor.tokenizer.decode(generated,skip_special_tokens=False)
                hits=text.count('[CC]')
                if hits!=last_hits:
                    spans=spans_from_text_tokens(self.processor.tokenizer,generated,plen);last_hits=hits
                self.hook.set_spans(spans)
            kw=dict(input_ids=cur,past_key_values=past,use_cache=True,logits_to_keep=1,
                attention_mask=torch.ones((1,plen+len(generated)),device=self.device,dtype=torch.long),
                cache_position=torch.arange(0,plen,device=self.device) if past is None else torch.tensor([plen+len(generated)-1],device=self.device))
            if past is None:kw['input_features']=x['input_features']
            out=self.model(**kw);past=out.past_key_values
            token=int(out.logits[0,-1].argmax());generated.append(token)
            if token==self.eos:break
            cur=torch.tensor([[token]],device=self.device)
            if progress and len(generated)%100==0:print(f'  generated {len(generated)} tokens in {time.perf_counter()-start:.1f}s',flush=True)
        return dict(raw=self.processor.tokenizer.decode(generated,skip_special_tokens=True),
            token_ids=generated,generated_tokens=len(generated),stop_reason='eos' if generated[-1]==self.eos else 'budget',
            seconds=time.perf_counter()-start)
'''
Before a full run, confirm that the template check passes, the adapter receives finite nonzero gradients, and cached generation agrees with the full-sequence check.
'''