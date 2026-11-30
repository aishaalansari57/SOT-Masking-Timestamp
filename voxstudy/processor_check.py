"""CPU processor/template check. Downloads tokenizer/config, NOT model weights."""
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
from transformers import AutoProcessor
from .core import VARIANTS,prompt,target,write_json
from .runtime import MODEL,Runtime
import torch
from .masking import spans_from_text_tokens

def main():
    p=AutoProcessor.from_pretrained(MODEL)
    row={'utterances':[{'speaker_id':s,'text':t} for s,t in [('A','Hello.'),('A','Another subject.'),('B','Good morning.'),('A','Goodbye.')]]}
    result={}
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'dummy.wav';sf.write(path,np.zeros(16000,np.float32),16000)
        for v in VARIANTS:
            m=[{'role':'user','content':[{'type':'audio','path':str(path)},{'type':'text','text':prompt(v)}]}]
            prefix=p.apply_chat_template(m,tokenize=True,return_dict=True,return_tensors='pt')
            text=target(row,v);ids=p.tokenizer.encode(text,add_special_tokens=False)
            full=p.apply_chat_template(m+[{'role':'assistant','content':text}],tokenize=True,return_dict=True,return_tensors='pt',continue_final_message=True)
            assert full['input_ids'][0].tolist()==prefix['input_ids'][0].tolist()+ids+[p.tokenizer.eos_token_id]
            spans=spans_from_text_tokens(p.tokenizer,ids)
            assert len(spans)==text.count('[CC]')
            result[v]=dict(template_matches=True,target=text,target_tokens=len(ids),cc_spans=spans)
        for v in ['P0','P1']:
            rt=Runtime.__new__(Runtime);rt.variant=v;rt.processor=p;rt.device=torch.device('cpu');rt.eos=p.tokenizer.eos_token_id
            result[v]=rt.validate_template(path,row)
            assert result[v]['prompt_tokens']>0
    print(result)
    out=Path('validation/processor-check.json');write_json(out,result)
if __name__=='__main__':main()
