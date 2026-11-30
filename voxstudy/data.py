"""Index existing LibriSpeech and build matched, portable conversation datasets."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import re
import numpy as np
import soundfile as sf
from .core import read_jsonl,write_json,write_jsonl,sha,fingerprint,turns,target,VARIANTS,words

SR=16000

# Published utterance totals: https://huggingface.co/datasets/openslr/librispeech_asr/blob/main/README.md
SOURCE_SUBSETS = {'train':'train-clean-100','dev':'dev-clean','test':'test-clean'}
EXPECTED_SOURCE_COUNTS = {'train':28539,'dev':2703,'test':2620}

def validate_source_rows(rows):
    """Validate metadata without requiring access to the original audio."""
    sets = {}; all_ids = set()
    for split in SOURCE_SUBSETS:
        if not rows[split]: raise ValueError(f'Empty source split {split}')
        ids = set(); speakers = set()
        for r in rows[split]:
            uid = r['utterance_id']
            if r['split'] != split: raise ValueError(f'Invalid split label: {uid}')
            if not isinstance(r['text'],str) or not words(r['text']):
                raise ValueError(f'Empty/nonlexical transcript: {split}/{uid}')
            frames = r['num_samples']
            if isinstance(frames,bool) or not isinstance(frames,int) or frames <= 0:
                raise ValueError(f'Expected positive integer num_samples: {split}/{uid}')
            if uid in ids or uid in all_ids: raise ValueError(f'Duplicate source utterance ID: {uid}')
            ids.add(uid); speakers.add(str(r['speaker_id']))
        all_ids.update(ids); sets[split] = speakers
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        if sets[a]&sets[b]: raise ValueError(f'Speaker leakage {a}/{b}')
    return rows

def index(root,out,allow_partial=False):
    """Validate all subsets before publishing manifests. Partial mode is explicit."""
    root=Path(root).resolve(); out=Path(out); rows_by_split={}; report={}
    for split,subset in SOURCE_SUBSETS.items():
        rows=[]; referenced=set(); transcripts=sorted((root/subset).rglob('*.trans.txt'))
        if not transcripts: raise FileNotFoundError(f'No transcripts under {root/subset}; extract the archive first.')
        for f in transcripts:
            lines=f.read_text(encoding='utf-8').splitlines()
            if not lines: raise ValueError(f'Empty transcript file: {f}')
            for line_no,line in enumerate(lines,1):
                parts=line.split(maxsplit=1)
                if len(parts)!=2 or not words(parts[1]):
                    raise ValueError(f'Empty/malformed transcript at {f}:{line_no}')
                uid,text=parts
                if not re.fullmatch(r'\d+-\d+-\d+',uid):
                    raise ValueError(f'Invalid LibriSpeech utterance ID at {f}:{line_no}: {uid}')
                p=f.parent/(uid+'.flac')
                if not p.is_file():raise FileNotFoundError(f'Missing audio for {uid}: {p}')
                try:info=sf.info(p)
                except (RuntimeError,OSError) as exc:raise ValueError(f'Unreadable audio metadata: {p}') from exc
                if info.samplerate!=SR or info.channels!=1:raise ValueError(f'Expected 16-kHz mono: {p}')
                if info.frames<=0:raise ValueError(f'Zero-length audio: {p}')
                referenced.add(p)
                rows.append(dict(utterance_id=uid,speaker_id=uid.split('-')[0],text=text,
                    audio=str(p.relative_to(root)),num_samples=info.frames,split=split))
        actual=set((root/subset).rglob('*.flac'))
        orphan=actual-referenced
        if orphan:raise ValueError(f'{subset}: {len(orphan)} audio files have no transcript; example: {sorted(orphan)[0]}')
        expected=EXPECTED_SOURCE_COUNTS[split]
        if not allow_partial and len(rows)!=expected:
            raise ValueError(f'{subset}: expected {expected:,} recordings, found {len(rows):,}. Restore/extract the complete subset. Use --allow-partial only for intentional small experiments.')
        rows_by_split[split]=rows
        report[split]=dict(subset=subset,expected_recordings=expected,recordings=len(rows),
            speakers=len({r['speaker_id'] for r in rows}),count_matches=len(rows)==expected,
            transcript_audio_inventory_matches=True)
        print(f'{split}: {len(rows):,} indexed; expected {expected:,}',flush=True)
    validate_source_rows(rows_by_split)
    # Validate every existing manifest before writing any new one.
    for split,rows in rows_by_split.items():
        dest=out/f'{split}.jsonl'
        if dest.exists() and read_jsonl(dest)!=rows:
            raise ValueError(f'{dest} differs; use a new sources directory.')
    out.mkdir(parents=True,exist_ok=True)
    for split,rows in rows_by_split.items():
        dest=out/f'{split}.jsonl'
        if not dest.exists():write_jsonl(dest,rows)
    write_json(out/'location.json',{'librispeech_root':str(root)})
    write_json(out/'source_audit.json',dict(allow_partial=allow_partial,subsets=report,
        note='Counts and transcript/audio pairing checked. This is not archive checksum verification or full waveform decoding.'))
    return rows_by_split

def check_sources(out):
    return validate_source_rows({s:read_jsonl(Path(out)/f'{s}.jsonl') for s in SOURCE_SUBSETS})


def rng_for(seed,*parts):
    # Separate streams: gap draws cannot depend on identity or utterance rejection.
    key=fingerprint([seed,*parts])
    return random.Random(int(key[:16],16))


def sample_gaps(n,rng):
    """IDENTICAL law at every boundary, before any identity assignment."""
    return [0. if rng.random()<0.1 else round(rng.uniform(0.,0.5)*SR)/SR for _ in range(n)]


def make_schedule(c,extras,identities,rng):
    """Uniform random change locations; random identities at actual changes."""
    n=c+1+extras
    change_positions=set(rng.sample(range(1,n),c))
    for _ in range(1000):
        seq=[rng.choice(identities)]
        for i in range(1,n):
            seq.append(rng.choice([x for x in identities if x!=seq[-1]]) if i in change_positions else seq[-1])
        if set(seq)==set(identities):return seq
    raise ValueError('Unable to use selected identities in schedule')


def plan(sources,c,rng,extras,min_s,max_s,gaps):
    n=c+1+extras
    if len(gaps)!=n-1:raise ValueError('Gap count does not match utterance count')
    # Gaps are drawn ONCE outside this retry loop and are never resampled to fit.
    upper=(max_s-sum(gaps))/n*1.8
    pools=defaultdict(list)
    for u in sources:
        if 0.3<=u['num_samples']/SR<=upper:pools[str(u['speaker_id'])].append(u)
    eligible=sorted(sp for sp,us in pools.items() if len(us)>=3)
    if len(eligible)<2:raise ValueError(f'Insufficient short sources for C{c}, extras={extras}, silence={sum(gaps):.2f}s')
    k=rng.randint(2,min(3,c+1,len(eligible)))
    canonical=make_schedule(c,extras,list(range(k)),rng)
    needed=Counter(canonical)
    speech_min=int(np.ceil((min_s-sum(gaps))*SR));speech_max=int(np.floor((max_s-sum(gaps))*SR))
    # Assign real identities to the already-drawn abstract schedule. Feasibility
    # may change the chosen people, never the change locations or gap values.
    def feasible(identities):
        if any(len(pools[identities[j]])<num for j,num in needed.items()):return False
        low=sum(sum(sorted(u['num_samples'] for u in pools[identities[j]])[:num]) for j,num in needed.items())
        high=sum(sum(sorted((u['num_samples'] for u in pools[identities[j]]),reverse=True)[:num]) for j,num in needed.items())
        return low<=speech_max and high>=speech_min
    identities=None
    for _ in range(1000):
        candidate=rng.sample(eligible,k)
        if feasible(candidate):identities=candidate;break
    if identities is None:
        # Random sampling above is a 1000-try shortcut; an exhaustive search over
        # every k-combination of eligible speakers only runs when it fails, and
        # finds a feasible assignment whenever one exists (never resamples gaps
        # or the change schedule -- same guarantee as the fast path above).
        for combo in combinations(eligible,k):
            if feasible(list(combo)):identities=list(combo);break
        else:raise ValueError('No source identities can fill the fixed random schedule and duration; add shorter sources.')
    seq=[identities[j] for j in canonical]
    for _ in range(2000):
        used=set();us=[];samples=0
        for position,sp in enumerate(seq):
            future=Counter(seq[position+1:])
            available={s:sorted((u for u in pools[s] if u['utterance_id'] not in used),key=lambda u:u['num_samples']) for s in set(seq[position:])}
            minimum_tail=sum(sum(u['num_samples'] for u in available[s][:num]) for s,num in future.items())
            pool=[]
            for u in available[sp]:
                tail=minimum_tail;num=future.get(sp,0)
                if num and u in available[sp][:num]:tail+=available[sp][num]['num_samples']-u['num_samples']
                if samples+u['num_samples']+tail<=speech_max:pool.append(u)
            if not pool:break
            u=rng.choice(pool);us.append(u);used.add(u['utterance_id']);samples+=u['num_samples']
        if len(us)==n and speech_min<=samples<=speech_max:return us,list(gaps)

    raise ValueError(f'Cannot fit fixed random C{c}/extras={extras} plan into {min_s}-{max_s}s. Add short sources; no cropping, gap or schedule resampling.')

def render(root,study,us,gaps,cid,split,condition,pair_id):
    chunks=[];utterances=[];offset=0
    for i,u in enumerate(us):
        audio,sr=sf.read(Path(root)/u['audio'],dtype='float32')
        if sr!=SR or audio.ndim!=1 or len(audio)!=u['num_samples']:raise ValueError('Source audio changed after indexing')
        chunks.append(audio)
        utterances.append(dict(speaker_id=str(u['speaker_id']),utterance_id=u['utterance_id'],text=u['text'],
            start_sample=offset,end_sample=offset+len(audio),source_audio=u['audio']))
        offset+=len(audio)
        if i<len(gaps):
            gap=round(gaps[i]*SR);chunks.append(np.zeros(gap,np.float32));offset+=gap
    audio=np.concatenate(chunks);rel=f'audio/{split}/{cid}.flac';dest=Path(study)/rel;dest.parent.mkdir(parents=True,exist_ok=True)
    # Reproducible 16-bit FLAC rendering of original lossless 16-bit sources.
    tmp=dest.with_suffix('.partial.flac');sf.write(tmp,audio,SR,subtype='PCM_16');tmp.replace(dest)
    row=dict(id=cid,pair_id=pair_id,split=split,condition=condition,audio=rel,audio_sha256=sha(dest),
        duration=len(audio)/SR,sample_rate=SR,utterances=utterances,gaps_seconds=gaps,
        natural_delivery_variation=True,topic_change_verified=False)
    row['changes']=len(turns(row))-1;row['speakers']=len({u['speaker_id'] for u in utterances})
    return row

def prepare(a):
    study=Path(a.study);study.mkdir(parents=True,exist_ok=True)
    sources=check_sources(a.sources)
    root=a.librispeech_root or json.loads((Path(a.sources)/'location.json').read_text())['librispeech_root']
    spec=dict(version=3,protocol='random-gaps-and-schedules-v3',seed=a.seed,train_per_c=a.train_per_c,dev_per_c=a.dev_per_c,test_per_c=a.test_per_c,
        pause_per_c=a.pause_per_c,pauses=[0.,.5,2.,5.],
        gap_law='iid: 10% zero; otherwise uniform[0,0.5] seconds; independent of identity',
        main_extra_utterances=[0,1,2,3],pause_extra_utterances=[1,2,3],
        pause_boundary_type='random same OR change; one selected splice per paired group',train_changes=[2,3,4,5],test_changes=list(range(2,10)),
        source_hashes={s:sha(Path(a.sources)/f'{s}.jsonl') for s in sources})
    if (study/'spec.json').exists() and json.loads((study/'spec.json').read_text())!=spec:
        raise ValueError('Dataset configuration changed: use a new STUDY directory.')
    write_json(study/'spec.json',spec)
    if (study/'data_lock.json').exists():
        audit(study,False)
        print('Existing completed dataset verified; reusing it.',flush=True)
        return
    manifests=[]
    for split in ['train','dev','test']:
        split_count=getattr(a,split+'_per_c');cs=range(2,6) if split!='test' else range(2,10)
        for c in cs:
            jobs=[('mixed',split_count)]
            if split=='test' and a.pause_per_c:jobs.append(('pause',a.pause_per_c))
            for kind,job_count in jobs:
                relative=f'manifests/{split}_C{c}_{kind}.jsonl';manifest=study/relative
                manifests.append(relative)
                if manifest.exists():
                    rows=read_jsonl(manifest)
                    if len(rows)!=job_count*(4 if kind=='pause' else 1):raise ValueError('Incomplete manifest')
                    for row in rows:
                        if not (study/row['audio']).is_file():raise FileNotFoundError(study/row['audio'])
                    print(f'Reusing {relative}',flush=True);continue
                rows=[]
                for i in range(job_count):
                    structure_rng=rng_for(a.seed,split,c,kind,i,'structure')
                    gaps_rng=rng_for(a.seed,split,c,kind,i,'gaps')
                    audio_rng=rng_for(a.seed,split,c,kind,i,'audio-and-identities')
                    extras=structure_rng.randint(1 if kind=='pause' else 0,3)
                    gaps=sample_gaps(c+extras,gaps_rng)
                    # Reserve 5s so every paired pause, regardless of boundary label,
                    # remains <=30s. Main speech duration remains 20-30s total.
                    us,gaps=plan(sources[split],c,audio_rng,extras,21. if kind=='pause' else 20.,25. if kind=='pause' else 30.,gaps)
                    cid=f'{split}-C{c}-{kind}-{i:05d}'
                    pair_boundary=None;pair_type=None
                    if kind=='pause':
                        pair_type=structure_rng.choice(['same','change'])
                        candidates=[j for j in range(len(us)-1) if (us[j]['speaker_id']==us[j+1]['speaker_id'])==(pair_type=='same')]
                        pair_boundary=structure_rng.choice(candidates)
                    for pause_value in (spec['pauses'] if kind=='pause' else [None]):
                        pg=list(gaps)
                        if pair_boundary is not None:pg[pair_boundary]=pause_value
                        suffix=f'-p{pause_value:g}' if kind=='pause' else ''
                        condition=f'pause_{pair_type}_{pause_value:g}' if kind=='pause' else ('same_speaker' if extras else 'alternating')
                        row=render(root,study,us,pg,cid+suffix,split,condition,cid)
                        row.update(extra_utterances=extras,paired_boundary_index=pair_boundary,paired_boundary_type=pair_type)
                        assert row['changes']==c and row['duration']<=30.0001
                        rows.append(row)
                    if (i+1)%25==0 or i+1==job_count:print(f'{split} C{c} {kind}: {i+1}/{job_count}',flush=True)
                write_jsonl(manifest,rows)
    lock=dict(spec=spec,manifests={p:sha(study/p) for p in manifests})
    write_json(study/'data_lock.json',lock)
    audit(study,False)

def load_study(study,split=None,verify_audio=False):
    study=Path(study);lock=json.loads((study/'data_lock.json').read_text());rows=[]
    for p,digest in lock['manifests'].items():
        if sha(study/p)!=digest:raise ValueError(f'Manifest modified: {p}')
        rows.extend(read_jsonl(study/p))
    if lock['spec'].get('version')!=3:raise ValueError('This release needs a NEW v3 dataset; do not reuse v1/v2 data locks.')
    for checked_split,cs in [('train',range(2,6)),('dev',range(2,6)),('test',range(2,10))]:
        for c in cs:
            main=[r for r in rows if r['split']==checked_split and r['changes']==c and not r['condition'].startswith('pause_')]
            if len(main)!=lock['spec'][checked_split+'_per_c']:raise ValueError(f'Wrong main count in {checked_split} C{c}')
            if checked_split=='test':
                paired=[r for r in rows if r['split']==checked_split and r['changes']==c and r['condition'].startswith('pause_')]
                if len(paired)!=4*lock['spec']['pause_per_c']:raise ValueError(f'Wrong matched-pause count in C{c}')
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate conversation IDs')
    ss={s:{u['speaker_id'] for r in rows if r['split']==s for u in r['utterances']} for s in ['train','dev','test']}
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        if ss[a]&ss[b]:raise ValueError('Conversation speaker leakage')
    for r in rows:
        if r['split'] in ['train','dev'] and (r['changes'] not in range(2,6) or r['duration']>30.0001):raise ValueError('Training boundary violation')
        if len(turns(r))-1!=r['changes']:raise ValueError('Wrong change label')
        if not (19.9999<=r['duration']<=30.0001):raise ValueError('Conversation outside 20-30s study bounds')
        if len(r['gaps_seconds'])!=len(r['utterances'])-1:raise ValueError('Gap/utterance length mismatch')
        if not r['condition'].startswith('pause_') and any(g<0 or g>.5 for g in r['gaps_seconds']):raise ValueError('Main gap outside shared random distribution')
        audio=study/r['audio']
        if not audio.is_file():raise FileNotFoundError(audio)
        if verify_audio and sha(audio)!=r['audio_sha256']:raise ValueError(f'Audio checksum mismatch: {audio}')
    return [r for r in rows if split is None or r['split']==split]

def boundary_records(rows):
    records=[]
    for r in rows:
        if r['condition'].startswith('pause_'):continue
        for i,gap in enumerate(r['gaps_seconds']):
            records.append((gap,int(r['utterances'][i]['speaker_id']!=r['utterances'][i+1]['speaker_id'])))
    return records


def gap_diagnostics(rows):
    records=boundary_records(rows);out={}
    for label,name in [(0,'same'),(1,'change')]:
        x=np.array([g for g,y in records if y==label])
        out[name]={'n':len(x),'mean':float(x.mean()) if len(x) else None,
            'quantiles':np.quantile(x,[0,.25,.5,.75,1]).tolist() if len(x) else [],
            'zero_fraction':float((x==0).mean()) if len(x) else None,
            'histogram':np.histogram(x,bins=[0,.000001,.125,.25,.375,.500001])[0].tolist()}
    # Rank statistic is descriptive: clustered boundaries are not independent samples.
    if records and out['same']['n'] and out['change']['n']:
        from scipy.stats import rankdata
        ranks=rankdata([x for x,y in records]);n1=out['change']['n'];n0=out['same']['n']
        rank_sum=sum(rank for rank,(_,y) in zip(ranks,records) if y)
        out['raw_gap_auc']=(rank_sum-n1*(n1+1)/2)/(n0*n1)
    out['scope']='Inserted main-dataset gaps only; natural leading/trailing silence is not measured.'
    return out


def audit(study,verify_audio=False):
    rows=load_study(study,verify_audio=verify_audio);report={}
    for split in ['train','dev','test']:
        rr=[r for r in rows if r['split']==split]
        schedules=Counter();adjacent=recurring=0
        for r in rr:
            ids={};seq=[]
            for u in r['utterances']:
                s=u['speaker_id'];ids.setdefault(s,len(ids)+1);seq.append(ids[s])
            schedules['-'.join(map(str,seq))]+=1
            adjacent+=int(any(a==b for a,b in zip(seq,seq[1:])))
            runseq=[t['speaker_id'] for t in turns(r)]
            recurring+=int(len(set(runseq))<len(runseq))
        report[split]=dict(recordings=len(rr),counts=dict(Counter(str(r['changes']) for r in rr)),
            conditions=dict(Counter(r['condition'] for r in rr)),
            extras=dict(Counter(str(r['extra_utterances']) for r in rr)),
            gap_diagnostics=gap_diagnostics(rr),max_duration=max([r['duration'] for r in rr],default=0),
            with_adjacent_same_speaker=adjacent,with_returning_speaker=recurring,
            unique_schedules=len(schedules),common_schedules=schedules.most_common(10))
    example=next((r for r in rows if r['condition']=='same_speaker'),rows[0])
    report['example']={'id':example['id'],'utterances':example['utterances'],
        'targets':{v:target(example,v) for v in VARIANTS}}
    write_json(Path(study)/'audit.json',report);print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('sources');q.add_argument('--librispeech-root',required=True);q.add_argument('--sources',required=True);q.add_argument('--allow-partial',action='store_true',help='Explicitly permit intentional subsets; safety checks remain enabled')
    q=sub.add_parser('prepare');q.add_argument('--sources',required=True);q.add_argument('--study',required=True);q.add_argument('--librispeech-root')
    for name,default in [('seed',1986),('train-per-c',1500),('dev-per-c',200),('test-per-c',500),('pause-per-c',100)]:q.add_argument('--'+name,type=int,default=default)
    q=sub.add_parser('audit');q.add_argument('--study',required=True);q.add_argument('--verify-audio',action='store_true')
    a=p.parse_args()
    if a.cmd=='sources':index(a.librispeech_root,a.sources,a.allow_partial)
    elif a.cmd=='prepare':
        if min(a.train_per_c,a.dev_per_c,a.test_per_c)<1 or a.pause_per_c<0:raise ValueError('Invalid dataset counts')
        prepare(a)
    else:audit(a.study,a.verify_audio)
if __name__=='__main__':main()
