"""Resumable epoch-boundary training and incremental evaluation."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import get_linear_schedule_with_warmup,set_seed
from .core import VARIANTS,BASELINES,EVAL_VARIANTS,prompt,target,sha,fingerprint,write_json,read_jsonl,score,summarize,code_fingerprint
from .data import load_study
from .runtime import Runtime,MODEL


def append(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def recover_jsonl(path):
    """Quarantine ONLY an incomplete trailing write; never ignore internal corruption."""
    path=Path(path)
    if not path.exists():return []
    raw=path.read_bytes();lines=raw.splitlines(keepends=True);rows=[];offset=0
    for i,line in enumerate(lines):
        try:rows.append(json.loads(line))
        except (ValueError,UnicodeDecodeError):
            if i!=len(lines)-1:raise
            tail=path.with_name(path.name+f'.partial-{time.time_ns()}')
            tail.write_bytes(raw[offset:])
            with path.open('r+b') as f:f.truncate(offset)
            return rows
        offset+=len(line)
    if raw and not raw.endswith(b'\n'):
        with path.open('ab') as f:f.write(b'\n')
    return rows

def eval_rows(rt,rows,study,path,max_tokens,continue_errors):
    path=Path(path);existing=recover_jsonl(path)
    valid_ids={r['id'] for r in rows}
    if len({r['id'] for r in existing})!=len(existing) or any(r['id'] not in valid_ids for r in existing):
        raise ValueError('Prediction IDs conflict with this evaluation dataset.')
    done={r['id'] for r in existing};rt.model.eval()
    for i,row in enumerate(rows):
        if row['id'] in done:continue
        print(f'Evaluating {i+1}/{len(rows)}: {row["id"]}',flush=True)
        try:
            pred=rt.infer(Path(study)/row['audio'],max_tokens,progress=True)
            record=dict(id=row['id'],condition=row['condition'],changes=row['changes'],pair_id=row['pair_id'],
                reference=target(row,rt.variant),**pred,metrics=score(row,pred['raw'],rt.variant))
            append(path,record);existing.append(record);done.add(row['id'])
            print(f'  WER={record["metrics"]["wer"]:.3f}; {pred["generated_tokens"]} tokens; {pred["stop_reason"]}',flush=True)
        except Exception as e:
            append(path.with_name(path.stem+'-errors.jsonl'),dict(id=row['id'],error=repr(e)))
            if not continue_errors:raise
            print(f'FAILED {row["id"]}: {e}',flush=True)
            if isinstance(e,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
    return existing

def save_checkpoint(run,rt,opt,scheduler,state):
    name=f'epoch-{state["epoch"]:03d}';parent=run/'checkpoints';parent.mkdir(exist_ok=True)
    final=parent/name;partial=parent/(name+'.partial')
    if final.exists():raise FileExistsError(final)
    if partial.exists():shutil.rmtree(partial)
    partial.mkdir();rt.model.save_pretrained(partial/'adapter')
    payload=dict(optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),state=state,
        random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
    torch.save(payload,partial/'training.pt')
    write_json(partial/'COMPLETE.json',{'epoch':state['epoch'],'files':{str(p.relative_to(partial)):sha(p) for p in partial.rglob('*') if p.is_file()}})
    partial.rename(final)
    write_json(run/'last.json',{'checkpoint':str(final.relative_to(run))})
    if state['best_epoch']==state['epoch']:write_json(run/'best.json',{'checkpoint':str(final.relative_to(run))})
    keep={json.loads((run/p).read_text())['checkpoint'] for p in ['last.json','best.json'] if (run/p).exists()}
    for p in parent.glob('epoch-*'):
        if p.is_dir() and not p.name.endswith('.partial') and str(p.relative_to(run)) not in keep:shutil.rmtree(p)
    return final

def checkpoint(run,which):
    pointer=Path(run)/f'{which}.json'
    if not pointer.exists():raise FileNotFoundError(f'No {which} complete checkpoint in {run}. If epoch 1 never completed, rerun train (not resume).')
    path=Path(run)/json.loads(pointer.read_text())['checkpoint']
    manifest=json.loads((path/'COMPLETE.json').read_text())
    for p,h in manifest['files'].items():
        if sha(path/p)!=h:raise ValueError(f'Incomplete/corrupted checkpoint: {path/p}')
    return path

def configure(a,run):
    old=json.loads((run/'config.json').read_text()) if (run/'config.json').exists() else None
    revision=old['revision'] if old else HfApi().model_info(MODEL,revision=a.revision).sha
    config=dict(code_fingerprint=code_fingerprint(),model=MODEL,revision=revision,variant=a.variant,prompt=prompt(a.variant),seed=a.seed,
        data_lock_sha256=sha(Path(a.study)/'data_lock.json'),epochs=a.epochs,patience=a.patience,min_epochs=a.min_epochs,
        grad_accum=a.grad_accum,lr=a.lr,warmup=a.warmup,rank=a.rank,max_new_tokens=a.max_new_tokens,
        precision='bf16',attention='sdpa',loss='mean target-token CE per example, then mean across accumulation group',
        train_limit=a.train_limit,dev_limit=a.dev_limit,mask_policy='training_and_inference_completed_text_tags',
        runtime_versions={k:__import__(k).__version__ for k in ['torch','transformers','peft']})
    if old and old!=config:raise ValueError('Run configuration changed. Use a new RUNS directory; resume must preserve the schedule.')
    write_json(run/'config.json',config);return config

def train(a):
    run=Path(a.run);run.mkdir(parents=True,exist_ok=True)
    # Prevent simultaneous jobs writing the same run; Linux advisory lock releases on crash.
    import fcntl
    guard=(run/'run.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=configure(a,run);set_seed(a.seed)
    preflight=Path(a.study)/'preflight'/f'{a.variant}.json'
    if not preflight.exists():raise RuntimeError(f'Run smoke {a.variant} on this GPU first.')
    check=json.loads(preflight.read_text())
    if check.get('revision')!=cfg['revision'] or check.get('data_lock_sha256')!=cfg['data_lock_sha256'] or check.get('code_fingerprint')!=cfg['code_fingerprint'] or not check.get('gradient_check') or check.get('preflight_status')!='passed' or not check.get('cache_check'):
        raise RuntimeError('Preflight does not match this model/data; rerun smoke.')
    rows=load_study(a.study);tr=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
    if a.train_limit:tr=tr[:a.train_limit]
    if a.dev_limit:dev=dev[:a.dev_limit]
    ck=checkpoint(run,'last') if a.resume else None
    if not a.resume and (run/'last.json').exists():raise ValueError('Existing completed epochs; use resume.')
    rt=Runtime(a.variant,cfg['revision'],a.cache,adapter=ck/'adapter' if ck else None,train=True,rank=a.rank)
    template=rt.validate_template(Path(a.study)/tr[0]['audio'],tr[0]);write_json(run/'template-check.json',template)
    opt=torch.optim.AdamW([p for p in rt.model.parameters() if p.requires_grad],lr=a.lr,weight_decay=.01)
    steps_per_epoch=math.ceil(len(tr)/a.grad_accum);total=steps_per_epoch*a.epochs
    scheduler=get_linear_schedule_with_warmup(opt,min(a.warmup,max(0,total-1)),total)
    state=dict(epoch=0,best_epoch=0,best_wer=float('inf'),bad_epochs=0,global_step=0,stopped=False)
    if ck:
        # Trusted checkpoints created by this package only (optimizer/RNG Python objects).
        payload=torch.load(ck/'training.pt',map_location='cpu',weights_only=False)
        opt.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler']);state=payload['state']
        random.setstate(payload['random']);np.random.set_state(payload['numpy']);torch.set_rng_state(payload['torch'])
        torch.cuda.set_rng_state_all(payload['cuda'])
        print(f'Resuming after complete epoch {state["epoch"]}',flush=True)
    if state['stopped'] or state['epoch']>=a.epochs:
        print('Run already completed or early-stopped. Evaluate the best checkpoint.',flush=True);return
    for epoch in range(state['epoch']+1,a.epochs+1):
        order=list(range(len(tr)));random.Random(a.seed+epoch).shuffle(order);rt.model.train();opt.zero_grad(set_to_none=True)
        running=0.;start=time.time()
        for base in range(0,len(order),a.grad_accum):
            group=order[base:base+a.grad_accum]
            for idx in group:
                row=tr[idx];loss=rt.loss(Path(a.study)/row['audio'],row)
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {row["id"]}')
                running+=float(loss.detach());(loss/len(group)).backward()
            torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad],1.)
            opt.step();scheduler.step();opt.zero_grad(set_to_none=True);state['global_step']+=1
            if state['global_step']%10==0 or base+len(group)==len(order):
                print(f'Epoch {epoch}/{a.epochs}: {base+len(group)}/{len(order)}, loss={running/(base+len(group)):.4f}, elapsed={time.time()-start:.0f}s',flush=True)
        # An interrupted validation is not reused after retraining the epoch.
        valpath=run/'validation'/f'epoch-{epoch:03d}.jsonl'
        if valpath.exists():valpath.rename(valpath.with_name(valpath.name+f'.interrupted-{time.time_ns()}'))
        preds=eval_rows(rt,dev,a.study,valpath,a.max_new_tokens,False)
        summary=summarize(preds,len(dev));wer=summary['wer']
        if summary['coverage']!=1 or wer is None:raise RuntimeError('Incomplete validation: no checkpoint or early-stop decision.')
        improved=wer<state['best_wer']
        if improved:state.update(best_wer=wer,best_epoch=epoch,bad_epochs=0)
        else:state['bad_epochs']+=1
        state['epoch']=epoch;state['stopped']=epoch>=a.min_epochs and state['bad_epochs']>=a.patience
        write_json(run/'validation'/f'epoch-{epoch:03d}-summary.json',summary)
        ck=save_checkpoint(run,rt,opt,scheduler,state)
        append(run/'history.jsonl',dict(**state,train_loss=running/len(tr),dev_wer=wer,checkpoint=str(ck)))
        print(f'Epoch {epoch} complete: dev WER={wer:.4%}; best={state["best_wer"]:.4%} at epoch {state["best_epoch"]}',flush=True)
        if state['stopped']:print('Early stopping.',flush=True);break

def evaluate(a):
    if a.variant in BASELINES and not a.pretrained:raise ValueError('P0/P1 require --pretrained; no trained adapter is used.')
    rows=load_study(a.study,a.split)
    if a.condition:rows=[r for r in rows if r['condition']==a.condition]
    if a.limit:rows=rows[:a.limit]
    if not rows:raise ValueError('Empty evaluation selection')
    run=Path(a.run);adapter=None
    if not a.pretrained:
        cfg=json.loads((run/'config.json').read_text())
        if cfg['variant']!=a.variant or cfg['data_lock_sha256']!=sha(Path(a.study)/'data_lock.json'):raise ValueError('Run/dataset mismatch')
        ck=checkpoint(run,'best');adapter=ck/'adapter';revision=cfg['revision'];model_digest=sha(ck/'COMPLETE.json')
    else:
        revision=HfApi().model_info(MODEL,revision=a.revision).sha;model_digest=revision
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    import fcntl
    guard=(out/'evaluation.lock').open('w');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(code_fingerprint=code_fingerprint(),runtime_versions={k:__import__(k).__version__ for k in ['torch','transformers','peft']},model=MODEL,revision=revision,checkpoint_digest=model_digest,variant=a.variant,prompt=prompt(a.variant),
        data_lock_sha256=sha(Path(a.study)/'data_lock.json'),ids=[r['id'] for r in rows],
        max_new_tokens=a.max_new_tokens,decoding='greedy_cached_bf16',pretrained=a.pretrained,
        input_mode=BASELINES.get(a.variant,'structured_instruction'),
        history_mask=bool(not a.pretrained and VARIANTS.get(a.variant,{}).get('mask',False)),
        reference_order=VARIANTS.get(a.variant,{}).get('order','chronological'),
        normalization='lowercase_alphanumeric_apostrophe_remove_known_tags_v1',language='en')
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Evaluation config changed; use a new output directory.')
    write_json(cp,config);set_seed(1986)
    rt=Runtime(a.variant,revision,a.cache,adapter=adapter,mask_history=config['history_mask'])
    rt.validate_template(Path(a.study)/rows[0]['audio'],rows[0])
    preds=eval_rows(rt,rows,a.study,out/'predictions.jsonl',a.max_new_tokens,True)
    summary=summarize(preds,len(rows));summary['speaker_metrics_applicable']=a.variant not in BASELINES;groups=defaultdict(list);expected=defaultdict(int)
    for r in rows:expected[f'C{r["changes"]}/{r["condition"]}']+=1
    for r in preds:groups[f'C{r["changes"]}/{r["condition"]}'].append(r)
    summary['groups']={k:summarize(groups[k],n) for k,n in expected.items()}
    summary['stop_reasons']={reason:sum(p['stop_reason']==reason for p in preds) for reason in ['eos','budget']}
    write_json(out/'summary.json',summary)
    # Matched-pause results: same pair ID, four silence durations.
    pairs=defaultdict(dict)
    for r in preds:
        if r['condition'].startswith('pause_'):pairs[r['pair_id']][r['condition']]=r['metrics']
    write_json(out/'matched-pauses.json',dict(pairs))
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2),flush=True)
    if summary['coverage']!=1:raise RuntimeError('Evaluation incomplete. Inspect errors and rerun the identical command to retry failures.')

def smoke(a):
    from .tests_gpu import smoke_full
    smoke_full(a)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    for name in ['train','evaluate','smoke']:
        q=sub.add_parser(name);q.add_argument('--study',required=True);q.add_argument('--variant',choices=EVAL_VARIANTS if name=='evaluate' else VARIANTS,required=True)
        q.add_argument('--run',default='runs/unused');q.add_argument('--cache');q.add_argument('--revision',default='main')
        q.add_argument('--max-new-tokens',type=int,default=2048)
        if name=='train':
            for key,default in [('epochs',30),('patience',3),('min-epochs',3),('grad-accum',8),('warmup',200),('rank',16),('seed',1986)]:q.add_argument('--'+key,type=int,default=default)
            q.add_argument('--lr',type=float,default=1e-4);q.add_argument('--resume',action='store_true');q.add_argument('--train-limit',type=int);q.add_argument('--dev-limit',type=int)
        elif name=='evaluate':
            q.add_argument('--output',required=True);q.add_argument('--split',choices=['train','dev','test'],default='test')
            q.add_argument('--pretrained',action='store_true');q.add_argument('--limit',type=int);q.add_argument('--condition')
        else:q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.max_new_tokens<1:raise ValueError('max-new-tokens must be positive')
    if a.cmd=='train':
        if min(a.epochs,a.patience,a.min_epochs,a.grad_accum,a.rank)<1 or a.min_epochs>a.epochs:raise ValueError('Invalid training settings')
        train(a)
    elif a.cmd=='evaluate':evaluate(a)
    else:smoke(a)
if __name__=='__main__':main()
