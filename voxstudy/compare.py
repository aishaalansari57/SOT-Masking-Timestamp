"""Compare completed evaluations only, with explicit matching checks."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from .core import read_jsonl,write_json,summarize,words

MATCH_FIELDS=['model','revision','data_lock_sha256','max_new_tokens','decoding','normalization','language','reference_order','runtime_versions','code_fingerprint']

def compare(inputs,output):
    runs=[];labels=set()
    for item in inputs:
        label,folder=item.split('=',1);path=Path(folder)
        if not label or label in labels:raise ValueError('Comparison labels must be nonempty and unique')
        labels.add(label)
        cfg=json.loads((path/'config.json').read_text());pred=read_jsonl(path/'predictions.jsonl')
        expected=cfg['ids'];actual=[p['id'] for p in pred]
        if not expected or len(actual)!=len(set(actual)) or set(expected)!=set(actual):
            raise ValueError(f'{label}: incomplete or duplicate predictions; finish evaluation first.')
        if any(k not in cfg for k in MATCH_FIELDS):raise ValueError(f'{label}: use v2 evaluation outputs with complete provenance.')
        if runs:
            first=runs[0]
            if cfg.get('scoring_code_fingerprint',cfg['code_fingerprint']) != first['config'].get('scoring_code_fingerprint',first['config']['code_fingerprint']):
                raise ValueError('Scoring implementations differ; rescore all compared runs together.')
            for k in MATCH_FIELDS:
                if cfg[k]!=first['config'][k]:raise ValueError(f'Cannot compare {label}: {k} differs.')
            if set(expected)!=set(first['config']['ids']):raise ValueError('Recording selections differ')
            original={p['id']:p for p in first['predictions']}
            for p in pred:
                ref=original[p['id']]
                if words(p['reference'])!=words(ref['reference']):raise ValueError('Normalized reference ordering differs')
                if (p['condition'],p['changes'],p['pair_id'])!=(ref['condition'],ref['changes'],ref['pair_id']):
                    raise ValueError('Condition metadata differs')
        runs.append(dict(label=label,path=str(path.resolve()),config=cfg,predictions=pred))
    if len(runs)<2:raise ValueError('Supply at least two result directories')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summaries={};table=[]
    for run in runs:
        groups=defaultdict(list)
        for p in run['predictions']:
            groups[p['condition']].append(p)
            if p['condition'] in ['alternating','same_speaker']:groups['main_test'].append(p)
        summaries[run['label']]={}
        for group,ps in sorted(groups.items()):
            summary=summarize(ps,len(ps));summary['budget_hits']=sum(p['stop_reason']=='budget' for p in ps)
            summaries[run['label']][group]=summary
            for metric,name in [('wer','WER (%)'),('boundary_count_accuracy','Raw boundary count accuracy (%)'),
                ('format_validity_rate','Format validity (%)'),
                ('boundary_count_accuracy_valid_format','Valid-format boundary count accuracy (%)'),
                ('boundary_precision','Boundary precision on aligned words (%)'),
                ('boundary_recall','Boundary recall on aligned words (%)'),
                ('boundary_alignment_coverage','Boundary alignment coverage (%)'),
                ('matched_word_speaker_error','Matched-word speaker error (%)'),
                ('false_change_rate_at_same_speaker_splices','False changes at same-speaker splice (%)'),
                ('paired_boundary_error','Error at selected paired boundary (%)')]:
                row=dict(system=run['label'],condition=group,metric=name,n=len(ps))
                for c in range(2,10):
                    selected=[p for p in ps if p['changes']==c]
                    value=summarize(selected,len(selected))[metric] if selected else None
                    row[f'C{c}']=None if value is None else round(100*value,4)
                value=summary[metric];row['Overall']=None if value is None else round(100*value,4)
                table.append(row)
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=['system','condition','metric','n']+[f'C{c}' for c in range(2,10)]+['Overall'])
    writer.writeheader();writer.writerows(table);(output/'comparison.csv').write_text(stream.getvalue())
    write_json(output/'comparison.json',dict(
        inputs=[{'label':r['label'],'path':r['path'],'pretrained':r['config']['pretrained'],
            'input_mode':r['config'].get('input_mode'),'history_mask':r['config'].get('history_mask')} for r in runs],
        matched_fields={k:runs[0]['config'][k] for k in MATCH_FIELDS},groups=summaries,
        notes=['Speaker metrics are null/not applicable for plain pretrained transcription.',
               'Main test is separate from matched pause variants. Conditions have correlated source recordings.',
               'P0 native ASR differs in prompting from SOT. Pretrained V0 versus fine-tuned V0 isolates adaptation under the same CC instruction.',
               'V0 versus V1 compares masking, with the same chronological CC targets.']))
    print('Comparison saved:',output/'comparison.csv',flush=True)
    return summaries

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',nargs='+',required=True,help='LABEL=/path/to/evaluation');p.add_argument('--output',required=True)
    a=p.parse_args();compare(a.results,a.output)
if __name__=='__main__':main()
