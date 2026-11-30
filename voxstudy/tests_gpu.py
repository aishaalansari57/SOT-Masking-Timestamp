"""Mandatory target-GPU preflight. Not a performance evaluation."""
from pathlib import Path
import torch
from huggingface_hub import HfApi
from .runtime import Runtime,MODEL
from .core import write_json,VARIANTS,sha,code_fingerprint
from .data import load_study
from .masking import spans_from_text_tokens

def smoke_full(a):
    revision=HfApi().model_info(MODEL,revision=a.revision).sha
    row=load_study(a.study,'train')[0];audio=Path(a.study)/row['audio']
    rt=Runtime(a.variant,revision,a.cache,train=True);report=rt.validate_template(audio,row)
    loss=rt.loss(audio,row);loss.backward()
    trainable=[p for p in rt.model.parameters() if p.requires_grad]
    if not torch.isfinite(loss) or not any(p.grad is not None and p.grad.abs().sum()>0 for p in trainable):raise RuntimeError('No finite nonzero LoRA gradient')
    report.update(code_fingerprint=code_fingerprint(),loss=float(loss.detach()),gradient_check=True,revision=revision,variant=a.variant,
        data_lock_sha256=sha(Path(a.study)/"data_lock.json"))
    rt.model.zero_grad(set_to_none=True);rt.model.eval()
    with torch.no_grad():
        x=rt.encode(audio);plen=x['input_ids'].shape[1]
        suffix=rt.target_ids('Hello. [CC] A different speaker.');ids=torch.cat([x['input_ids'],torch.tensor([suffix],device=rt.device)],dim=1)
        if rt.hook:rt.hook.set_spans(spans_from_text_tokens(rt.processor.tokenizer,suffix,plen))
        full=rt.model(input_ids=ids,input_features=x['input_features'],use_cache=False).logits[:,plen-1:]
        parts=[];past=None
        for j in range(len(suffix)+1):
            cur=x['input_ids'] if j==0 else ids[:,plen+j-1:plen+j]
            if rt.hook:rt.hook.set_spans(spans_from_text_tokens(rt.processor.tokenizer,suffix[:j],plen))
            kw={'input_features':x['input_features']} if j==0 else {}
            out=rt.model(input_ids=cur,past_key_values=past,use_cache=True,logits_to_keep=1,
                cache_position=torch.arange(plen,device=rt.device) if j==0 else torch.tensor([plen+j-1],device=rt.device),
                attention_mask=torch.ones(1,plen+j,device=rt.device,dtype=torch.long),**kw)
            parts.append(out.logits);past=out.past_key_values
        cached=torch.cat(parts,dim=1);diff=float((full.float()-cached.float()).abs().max())
        report['cached_logits_max_absolute_difference']=diff
        # BF16 kernels may change rounding between prefill and one-token calls.
        if diff>.3:raise RuntimeError(f'Cached/full logits differ by {diff}; inspect before training.')
    del full,cached,parts,past,out
    pred=rt.infer(audio,min(a.max_new_tokens,32))
    report.update(generation=pred,gpu=torch.cuda.get_device_name(),peak_memory_gb=torch.cuda.max_memory_allocated()/1e9,
        mask_hook_calls=rt.hook.calls if rt.hook else 0)
    if VARIANTS[a.variant]['mask'] and not report['mask_hook_calls']:raise RuntimeError('Mask hook never ran')
    write_json(a.output,report);print('GPU preflight passed:',a.output,flush=True)
