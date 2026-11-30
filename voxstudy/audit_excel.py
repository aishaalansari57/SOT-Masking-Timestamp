"""Export a reproducible, stratified manual audit of an existing prepared study."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
from .core import target, sha, write_json, fingerprint
from .data import load_study

def select_rows(rows, per_group=2, seed=1986):
    if per_group<1:raise ValueError('per-group must be positive')
    groups=defaultdict(list)
    for r in rows:
        # Sample pause families, retaining ALL duration variants of the chosen pair.
        key=(r['split'],r['changes'],'paired_pause' if r['condition'].startswith('pause_') else r['condition'])
        groups[key].append(r)
    selected={}
    for key,items in sorted(groups.items()):
        rng=random.Random(int(fingerprint([seed,*key])[:16],16))
        if key[-1]=='paired_pause':
            families=defaultdict(list)
            for r in items:families[r['pair_id']].append(r)
            keys=sorted(families)
            chosen=[r for k in rng.sample(keys,min(per_group,len(keys))) for r in families[k]]
        else:chosen=rng.sample(sorted(items,key=lambda r:r['id']),min(per_group,len(items)))
        for r in chosen:selected[r['id']]=r
    return sorted(selected.values(),key=lambda r:(r['split'],r['changes'],r['pair_id'],r['condition'],r['id']))

def export_audit(study,output,per_group=2,seed=1986):
    # Installed in the user's environment; no model or GPU is loaded.
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter
    study=Path(study).resolve();output=Path(output)
    if output.exists():raise FileExistsError(f'Preserve your review: choose a new output filename: {output}')
    rows=select_rows(load_study(study),per_group,seed)
    wb=Workbook();review=wb.active;review.title='Conversations'
    review.append(['Conversation ID','Split','C changes','Condition','Pair ID','Duration (s)','Speakers','Audio path','Audio correct?','Speaker sequence correct?','Transcript correct?','Gaps correct?','Reviewer','Notes'])
    utter=wb.create_sheet('Utterances')
    utter.append(['Conversation ID','Utterance index (1-based)','Source utterance ID','Speaker ID','Local SC ID','Start (s)','End (s)','Duration (s)','Gap before (s)','Change from previous?','Transcript','Source audio relative path','Speaker correct?','Text correct?','Timing correct?','Notes'])
    targets=wb.create_sheet('Targets')
    targets.append(['Conversation ID','Variant','Expected output','Order correct?','Markers correct?','Notes'])
    for r in rows:
        review.append([r['id'],r['split'],r['changes'],r['condition'],r['pair_id'],r['duration'],r['speakers'],str(study/r['audio']),None,None,None,None,None,None])
        names={};prev=None;end=0;sr=r['sample_rate']
        for i,u in enumerate(r['utterances']):
            speaker=str(u['speaker_id']);names.setdefault(speaker,len(names)+1)
            utter.append([r['id'],i+1,u['utterance_id'],speaker,names[speaker],u['start_sample']/sr,u['end_sample']/sr,(u['end_sample']-u['start_sample'])/sr,None if i==0 else (u['start_sample']-end)/sr,None if i==0 else speaker!=prev,u['text'],u['source_audio'],None,None,None,None])
            prev=speaker;end=u['end_sample']
        for v in ('P0','P1','V0','V1','V2','V3','V4'):
            targets.append([r['id'],v,target(r,v),None,None,None])
    instructions=wb.create_sheet('Instructions')
    for row in [
        ['Manual dataset audit','Instructions'],
        ['Sampling',f'Up to {per_group} per split/C/main condition, plus {per_group} pause families per split/C. Seed {seed}.'],
        ['Selected conversations',len(rows)],
        ['Study',str(study)],
        ['Dataset lock SHA256',sha(study/'data_lock.json')],
        ['Review','Listen to each conversation and check the utterance sequence, speaker returns, transcript and inserted gaps. Then check each serialized target.'],
        ['Statuses','Blue cells are manual inputs: Not checked, Correct, Incorrect, Unsure. No human judgment is prefilled.'],
        ['Paired pauses','All duration variants of each selected pair are retained. Compare their content and identities; only the selected gap should differ.'],
        ['Paths','Audio paths refer to the machine where you run this export. They are not downloadable Drive links. Use Colab/your audio player to listen, or copy the audio separately.'],
        ['Times','Start/end times describe source-utterance placement, not forced-aligned word boundaries. Gap values are inserted silence.'],
        ['Speaker IDs','Local SC IDs follow first appearance within each conversation. C counts identity changes, not unique speakers.'],
        ['Targets','V0/V1 chronological CC; V2 chronological recurring SC; V3 grouped CC; V4 grouped SC. Targets are generated references, not model predictions.'],
        ['Limit','A stratified review sample is not a population error-rate estimate. No audio is embedded and no automated listening check is claimed.']]:instructions.append(row)
    input_ranges={'Conversations':['I2:L'+str(review.max_row)],'Utterances':['M2:O'+str(utter.max_row)],'Targets':['D2:E'+str(targets.max_row)]}
    for ws in wb:
        ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='17365D');cell.font=Font(color='FFFFFF',bold=True);cell.alignment=Alignment(wrap_text=True,vertical='top')
        ws.row_dimensions[1].height=34
        for row in ws.iter_rows(min_row=2):
            for c in row:
                # Treat source text as text even if it starts with '='.
                if isinstance(c.value,str):c.data_type='s'
                c.alignment=Alignment(vertical='top',wrap_text=True)
            ws.row_dimensions[row[0].row].height=60
        for col in range(1,ws.max_column+1):ws.column_dimensions[get_column_letter(col)].width=22
        ws.column_dimensions['A'].width=42
        for ref in input_ranges.get(ws.title,[]):
            dv=DataValidation(type='list',formula1='"Not checked,Correct,Incorrect,Unsure"',allow_blank=True);dv.errorTitle='Choose a review status';dv.error='Use a value from the list.';dv.showErrorMessage=True;ws.add_data_validation(dv);dv.add(ref)
            for row in ws[ref]:
                for c in row:c.fill=PatternFill('solid',fgColor='EAF3FF');c.font=Font(color='0000FF')
    review.column_dimensions['H'].width=65;review.column_dimensions['N'].width=50
    utter.column_dimensions['K'].width=85;utter.column_dimensions['L'].width=55
    targets.column_dimensions['C'].width=110;targets.column_dimensions['F'].width=50
    instructions.column_dimensions['B'].width=110
    for ws,cols in ((review,['F']),(utter,['F','G','H','I'])):
        for col in cols:
            for cell in ws[col][1:]:cell.number_format='0.000'
    output.parent.mkdir(parents=True,exist_ok=True)
    wb.save(output)
    write_json(output.with_suffix('.sample.json'),dict(seed=seed,per_group=per_group,study=str(study),data_lock_sha256=sha(study/'data_lock.json'),ids=[r['id'] for r in rows]))
    print(f'Manual audit: {output} ({len(rows)} conversations)')
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True);p.add_argument('--output',required=True);p.add_argument('--per-group',type=int,default=2);p.add_argument('--seed',type=int,default=1986)
    a=p.parse_args();export_audit(a.study,a.output,a.per_group,a.seed)
if __name__=='__main__':main()
