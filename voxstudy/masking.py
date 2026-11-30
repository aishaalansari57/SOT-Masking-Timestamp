"""Historical text-tag masking. Applies only to language decoder self-attention.

Voxtral uses its original vocabulary: [CC] can occupy multiple tokens. A tag is
masked only once its complete spelling is in the decoder input. For query i,
block its constituent key positions j when j < i and tag_end - 1 <= i.
The current position (diagonal), prompt/audio, ordinary words, and incomplete
markers remain available. This is an adaptation, not atomic-token replication.
"""
import re
import torch


def spans_from_text_tokens(tokenizer, ids, offset=0):
    text=tokenizer.decode(ids,skip_special_tokens=False)
    hits=list(re.finditer(r'\[CC\]',text))
    if not hits:return []
    ends=[0]+[len(tokenizer.decode(ids[:i],skip_special_tokens=False)) for i in range(1,len(ids)+1)]
    result=[]
    for h in hits:
        indices=[i for i in range(len(ids)) if ends[i]<h.end() and ends[i+1]>h.start()]
        if indices:result.append((offset+indices[0],offset+indices[-1]+1))
    return result


def compose_mask(native, qpos, kpos, spans, dtype, device, sliding_window=None):
    q=qpos.to(device).view(-1,1);k=kpos.to(device).view(1,-1)
    allowed=k<=q
    if sliding_window:allowed &= k>q-sliding_window
    for start,end in spans:
        allowed &= ~((k>=start)&(k<end)&(k<q)&(q>=end-1))
    floor=torch.finfo(dtype).min
    extra=torch.zeros((1,1,len(qpos),len(kpos)),device=device,dtype=dtype).masked_fill(~allowed[None,None],floor)
    if native is not None:
        if native.ndim!=4 or native.shape[-2:]!=extra.shape[-2:]:
            raise ValueError(f'Unsupported native attention mask {native.shape}, expected {extra.shape}; no silent fallback.')
        if native.dtype==torch.bool:extra=extra.masked_fill(~native,floor)
        else:extra=torch.minimum(extra,native.to(dtype))
    return extra


class HistoryMask:
    def __init__(self, language_model):
        self.spans=[];self.handles=[];self.calls=0
        layers=language_model.model.layers
        for layer in layers:
            self.handles.append(layer.self_attn.register_forward_pre_hook(self._hook,with_kwargs=True))
    def _hook(self,module,args,kwargs):
        hidden=kwargs.get('hidden_states',args[0] if args else None)
        if hidden.shape[0]!=1:raise ValueError('History masking currently requires batch size 1.')
        cp=kwargs.get('cache_position')
        if cp is None:raise ValueError('Missing cache_position; pinned Transformers runtime required.')
        cache=kwargs.get('past_key_values')
        if cache is None:klen,offset=hidden.shape[1],0
        else:klen,offset=cache.get_mask_sizes(cp,module.layer_idx)
        kp=torch.arange(offset,offset+klen,device=hidden.device)
        kwargs['attention_mask']=compose_mask(kwargs.get('attention_mask'),cp,kp,self.spans,hidden.dtype,hidden.device,
            getattr(module.config,'sliding_window',None))
        self.calls+=1
        return args,kwargs
    def set_spans(self,spans):self.spans=list(spans)
    def close(self):
        for h in self.handles:h.remove()
        self.handles=[]
