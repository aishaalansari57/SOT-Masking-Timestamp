"""Re-score saved raw predictions without loading a model or rewriting originals."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from .core import read_jsonl, write_json, write_jsonl, sha, score, summarize, target, output_format_errors, BASELINES, code_fingerprint

def rescore(study, source, output):
    study,source,output=map(Path,(study,source,output))
    cfg=json.loads((source/'config.json').read_text())
    if sha(study/'data_lock.json')!=cfg['data_lock_sha256']:raise ValueError('Dataset lock differs')
    lock=json.loads((study/'data_lock.json').read_text()); rows={}
    for name,digest in lock['manifests'].items():
        if sha(study/name)!=digest:raise ValueError('Manifest changed: '+name)
        for row in read_jsonl(study/name):
            if row['id'] in rows:raise ValueError('Duplicate dataset ID')
            rows[row['id']]=row
    preds=read_jsonl(source/'predictions.jsonl'); ids=[p['id'] for p in preds]
    if len(ids)!=len(set(ids)) or set(ids)!=set(cfg['ids']):raise ValueError('Complete unique predictions required')
    variant=cfg['variant'];groups=defaultdict(list);pairs=defaultdict(dict)
    for p in preds:
        row=rows[p['id']]
        if p['reference']!=target(row,variant):raise ValueError('Reference differs')
        if (p['condition'],p['changes'],p['pair_id'])!=(row['condition'],row['changes'],row['pair_id']):raise ValueError('Metadata differs')
        p['metrics']=score(row,p['raw'],variant)
        p['format_errors']=[] if variant in BASELINES else output_format_errors(p['raw'],variant)
        groups[f'C{row["changes"]}/{row["condition"]}'].append(p)
        if row['condition'].startswith('pause_'):pairs[row['pair_id']][row['condition']]=p['metrics']
    # Create only after validation; refuse existing destinations, including the source.
    output.mkdir(parents=True,exist_ok=False)
    cfg['scoring_code_fingerprint']=code_fingerprint()
    cfg['rescored_from']=str(source.resolve())
    write_json(output/'config.json',cfg);write_jsonl(output/'predictions.jsonl',preds)
    summary=summarize(preds,len(cfg['ids']))
    summary['speaker_metrics_applicable']=variant not in BASELINES
    summary['groups']={k:summarize(v,len(v)) for k,v in groups.items()}
    summary['stop_reasons']={k:sum(p['stop_reason']==k for p in preds) for k in ('eos','budget')}
    write_json(output/'summary.json',summary);write_json(output/'matched-pauses.json',dict(pairs))
    print('Rescored without generation:',output)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();rescore(a.study,a.input,a.output)
if __name__=='__main__':main()
