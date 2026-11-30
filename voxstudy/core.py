"""Pure data/target/metric logic, independent of the model runtime."""
import hashlib
import itertools
import json
import re
from pathlib import Path

VARIANTS = {
    'V0': {'order': 'chronological', 'tags': 'cc', 'mask': False},
    'V1': {'order': 'chronological', 'tags': 'cc', 'mask': True},
    'V2': {'order': 'chronological', 'tags': 'sc', 'mask': False},
    'V3': {'order': 'grouped', 'tags': 'cc', 'mask': False},
    'V4': {'order': 'grouped', 'tags': 'sc', 'mask': False},
}
BASELINES = {'P0': 'native_transcription', 'P1': 'plain_instruction'}
EVAL_VARIANTS = tuple(VARIANTS) + tuple(BASELINES)
TAG = re.compile(r'\[(?:CC|SC\d+)\]')

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)); tmp.replace(path)

def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)); tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", TAG.sub(' ', text).lower())

def turns(row):
    """Adjacent utterances with the same identity belong to a single turn."""
    result = []
    for u in row['utterances']:
        speaker = str(u['speaker_id']); text = u['text'].strip()
        if result and result[-1]['speaker_id'] == speaker:
            result[-1]['text'] += ' ' + text
        else:
            result.append({'speaker_id': speaker, 'text': text})
    return result

def blocks(row, variant):
    spec = VARIANTS[variant]; ts = turns(row)
    names = list(dict.fromkeys(t['speaker_id'] for t in ts))
    ids = {s: i+1 for i,s in enumerate(names)}
    if spec['order'] == 'grouped':
        ts = [{'speaker_id': s, 'text': ' '.join(t['text'] for t in ts if t['speaker_id']==s)} for s in names]
    return [(ids[t['speaker_id']], t['text']) for t in ts]

def target(row, variant):
    if variant in BASELINES: return ' '.join(u['text'].strip() for u in row['utterances'])
    bs = blocks(row, variant)
    if VARIANTS[variant]['tags'] == 'cc': return ' [CC] '.join(t for _,t in bs)
    return ' '.join(f'[SC{s}] {t}' for s,t in bs)

def prompt(variant):
    if variant == 'P0': return None  # Native transcription request, language=en.
    if variant == 'P1': return 'Transcribe all English speech verbatim in chronological order. Output only the transcript, without speaker labels, timestamps, or commentary.'
    spec = VARIANTS[variant]
    order = ('Keep all speech in chronological order.' if spec['order']=='chronological' else
        'Group all utterances of each speaker into one block. Order speakers by their first appearance in the audio. Preserve utterance order within each speaker block. Do not reorder the audio mentally by topic.')
    tags = ('Insert [CC] between consecutive speaker turns, never at the start.' if spec['order']=='chronological' else
        'Insert [CC] between speaker blocks, never at the start.') if spec['tags']=='cc' else (
        'Start each speaker block or turn with [SC1], [SC2], and so on. Assign IDs by first appearance in this recording. Reuse the same ID whenever a speaker returns.')
    return ('Transcribe all English speech verbatim. ' + order + ' ' + tags +
        ' A pause, a different topic, or a change in delivery does not by itself mean a new speaker. Combine adjacent utterances from the same speaker. Output only the transcript and the required tags, without commentary.')

def output_format_errors(text, variant):
    """Validate serialization grammar, not reference boundary placement.

    A syntactically valid marker can still occur at the wrong word boundary.
    Never repair predictions here: keep lexical scoring and raw output intact.
    """
    spec = VARIANTS[variant]
    matches = list(TAG.finditer(text))
    segments = [text[a:b] for a,b in zip(
        [0] + [m.end() for m in matches],
        [m.start() for m in matches] + [len(text)])]
    errors = []
    if not words(text): errors.append('empty_transcript')
    remainder = TAG.sub('', text)
    if '[' in remainder or ']' in remainder:
        errors.append('unknown_or_unbalanced_bracket')
    if spec['tags'] == 'cc':
        if any(m.group() != '[CC]' for m in matches):
            errors.append('unexpected_speaker_label')
        # A CC must separate two nonempty lexical blocks. Punctuation is not speech.
        if matches:
            if not words(segments[0]): errors.append('leading_separator')
            if not words(segments[-1]): errors.append('trailing_separator')
            if any(not words(t) for t in segments[1:-1]):
                errors.append('empty_internal_block')
    else:
        if not matches or words(segments[0]): errors.append('missing_initial_speaker_label')
        if any(not words(t) for t in segments[1:]): errors.append('empty_speaker_block')
        seen = set(); previous = None
        for m in matches:
            tag = m.group()
            if not tag.startswith('[SC'):
                errors.append('unexpected_cc_separator'); continue
            label = int(tag[3:-1])
            if label < 1 or tag != f'[SC{label}]':
                errors.append('invalid_speaker_label')
            if label not in seen:
                if label != len(seen)+1: errors.append('nonsequential_first_appearance')
                seen.add(label)
            elif spec['order'] == 'grouped':
                errors.append('repeated_grouped_speaker')
            if label == previous: errors.append('adjacent_repeated_speaker_label')
            previous = label
    return list(dict.fromkeys(errors))


def parse_output(text, variant):
    matches = list(TAG.finditer(text)); result=[]; current=0 if VARIANTS[variant]['tags']=='sc' else 1
    start=0
    for m in matches:
        ws=words(text[start:m.start()])
        if ws: result.append((current,ws))
        tag=m.group()
        if VARIANTS[variant]['tags']=='sc':
            if tag.startswith('[SC'): current=int(tag[3:-1])
        elif tag=='[CC]': current+=1
        start=m.end()
    ws=words(text[start:])
    if ws: result.append((current,ws))
    # Preserve the existing API; malformed counts distinct detected issue categories.
    return result,len(output_format_errors(text, variant))

def align(ref, hyp):
    """Levenshtein traceback; deterministic tie priority match/sub, del, ins."""
    n,m=len(ref),len(hyp); d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0]=i
    for j in range(m+1): d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1): d[i][j]=min(d[i-1][j-1]+(ref[i-1]!=hyp[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    pairs=[];i=n;j=m
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(ref[i-1]!=hyp[j-1]): pairs.append((i-1,j-1));i-=1;j-=1
        elif i and d[i][j]==d[i-1][j]+1: pairs.append((i-1,None));i-=1
        else: pairs.append((None,j-1));j-=1
    return d[n][m],list(reversed(pairs))

def score(row, text, variant):
    if variant in BASELINES:
        rw=words(target(row,variant));hw=words(text);edits,pairs=align(rw,hw)
        return dict(words=len(rw),word_errors=edits,wer=edits/max(1,len(rw)),
            substitutions=sum(i is not None and j is not None and rw[i]!=hw[j] for i,j in pairs),
            deletions=sum(j is None for i,j in pairs),insertions=sum(i is None for i,j in pairs))
    rb=[(s,words(t)) for s,t in blocks(row,variant)]; hb,malformed=parse_output(text,variant)
    rw=[w for _,ws in rb for w in ws]; hw=[w for _,ws in hb for w in ws]
    rs=[s for s,ws in rb for _ in ws]; hs=[s for s,ws in hb for _ in ws]
    edits,pairs=align(rw,hw)
    expected=len(rb)-1
    if VARIANTS[variant]['tags']=='cc': predicted=text.count('[CC]')
    else: predicted=sum(a[0]!=b[0] for a,b in zip(hb,hb[1:]))
    out=dict(words=len(rw),word_errors=edits,wer=edits/max(1,len(rw)),
        expected_boundaries=expected,predicted_boundaries=predicted,boundary_count_exact=int(expected==predicted),
        format_valid=int(malformed==0),
        boundary_count_exact_valid_format=int(expected==predicted and malformed==0),
        malformed=malformed,substitutions=sum(i is not None and j is not None and rw[i]!=hw[j] for i,j in pairs),
        deletions=sum(j is None for i,j in pairs),insertions=sum(i is None for i,j in pairs))
    if VARIANTS[variant]['tags']=='sc':
        matched=[(i,j) for i,j in pairs if i is not None and j is not None and rw[i]==hw[j]]
        out['matched_words']=len(matched)
        out['matched_word_speaker_errors']=sum(rs[i]!=hs[j] for i,j in matched)
        out['speaker_count_exact']=int(len(set(rs))==len({s for s in hs if s>0}))
    if VARIANTS[variant]['order']=='chronological':
        # Boundary precision/recall only where both neighboring words align exactly.
        exact={i:j for i,j in pairs if i is not None and j is not None and rw[i]==hw[j]}
        tp=fp=fn=eligible=0; eligible_same=0
        for i in range(1,len(rw)):
            if i-1 not in exact or i not in exact or exact[i]!=exact[i-1]+1: continue
            j=exact[i];r=rs[i]!=rs[i-1];h=hs[j]!=hs[j-1]
            eligible+=1;eligible_same+=int(not r);tp+=int(r and h);fp+=int(not r and h);fn+=int(r and not h)
        out.update(boundary_tp=tp,boundary_fp=fp,boundary_fn=fn,
                   predicted_aligned_boundaries=tp+fp,reference_aligned_boundaries=tp+fn,aligned_adjacencies=eligible,
                   total_adjacencies=max(0,len(rw)-1),aligned_same_speaker_adjacencies=eligible_same)
        # Specifically the splice between two natural utterances of the SAME person.
        n=0; pause_n=0;pause_fp=0;pause_total=0
        us=row['utterances']
        for k,u in enumerate(us[:-1]):
            n+=len(words(u['text']))
            if str(u['speaker_id'])!=str(us[k+1]['speaker_id']): continue
            pause_total+=1
            if n-1 in exact and n in exact and exact[n]==exact[n-1]+1:
                pause_n+=1; pause_fp+=int(hs[exact[n]]!=hs[exact[n-1]])
        out.update(same_speaker_splices=pause_total,aligned_same_speaker_splices=pause_n,false_changes_at_same_speaker_splices=pause_fp)
        selected=row.get('paired_boundary_index')
        if selected is not None:
            n=sum(len(words(u['text'])) for u in us[:selected+1])
            out.update(paired_boundaries=1,aligned_paired_boundaries=0,paired_boundary_errors=0)
            if n-1 in exact and n in exact and exact[n]==exact[n-1]+1:
                expected=str(us[selected]['speaker_id'])!=str(us[selected+1]['speaker_id'])
                predicted=hs[exact[n]]!=hs[exact[n-1]]
                out.update(aligned_paired_boundaries=1,paired_boundary_errors=int(expected!=predicted))

    return out

def summarize(records, expected):
    good=[r['metrics'] for r in records if 'metrics' in r]; sums={}
    for r in good:
        for k,v in r.items():
            if k!='wer': sums[k]=sums.get(k,0)+v
    def ratio(a,b): return sums.get(a,0)/sums[b] if sums.get(b,0) else None
    def average_if_complete(key):
        return sum(r[key] for r in good)/len(good) if good and all(key in r for r in good) else None
    return dict(n=len(good),expected=expected,coverage=len(good)/expected if expected else 0,
        wer=ratio('word_errors','words'),boundary_count_accuracy=sums.get('boundary_count_exact',0)/len(good) if good and 'boundary_count_exact' in sums else None,
        format_validity_rate=average_if_complete('format_valid'),
        boundary_count_accuracy_valid_format=average_if_complete('boundary_count_exact_valid_format'),
        boundary_precision=ratio('boundary_tp', 'predicted_aligned_boundaries'),
        boundary_recall=ratio('boundary_tp', 'reference_aligned_boundaries'),
        boundary_alignment_coverage=ratio('aligned_adjacencies','total_adjacencies'),
        matched_word_speaker_error=ratio('matched_word_speaker_errors','matched_words'),
        false_change_rate_at_same_speaker_splices=ratio('false_changes_at_same_speaker_splices','aligned_same_speaker_splices'),
        splice_alignment_coverage=ratio('aligned_same_speaker_splices','same_speaker_splices'),
        paired_boundary_error=ratio('paired_boundary_errors','aligned_paired_boundaries'),
        paired_boundary_alignment_coverage=ratio('aligned_paired_boundaries','paired_boundaries'),
        counts=sums)


def code_fingerprint():
    return fingerprint({p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
