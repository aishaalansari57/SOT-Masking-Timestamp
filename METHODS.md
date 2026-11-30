# Experimental definitions

Let utterance u_i contain text w_i and true source identity s_i. Adjacent utterances
with the same identity form one turn, even if a silence is inserted. The number of
chronological changes is C = sum_{i=2}^N 1[s_i != s_{i-1}]. Source identities remain
private labels in metadata; output IDs 1,...,K are assigned by first occurrence.

Chronological serialization keeps the turn order. Grouped serialization concatenates
all text for each identity, preserving that person's utterance order, then concatenates
speaker blocks in order of first occurrence. Thus chronological CC contains C markers,
while grouped CC contains K-1 markers. The grouped systems perform speaker-conditioned
reordering as well as transcription; they are not merely alternate spellings of the
same chronological task. The same waveforms are used by all variants.

## Training

Loss is next-token cross entropy on assistant target tokens and EOS only:
L = -(1/M) sum_t log p(y_t | audio, prompt, y_<t).
Prompt/audio-placeholder labels are -100 and ignored. Loss is averaged per example,
then averaged across each accumulation group (including a short final group).
All variants begin from the same base model revision and seed; each trains independent
language-decoder LoRA adapters. There is no separate speaker loss, timestamp loss,
external speaker embedding or voice-conversion component in this release.

## Historical CC attention mask

The original tokenizer spells [CC] with existing tokens; under the tested tokenizer,
standalone [CC] uses three IDs. Context-dependent tokenization can differ, so span
locations are recovered from the decoded target, rather than hard-coded token IDs.

For a complete marker whose constituent token indices are [a,b), query i cannot attend
to key j if a <= j < b, j < i, and i >= b-1. Native causal/padding/window restrictions
also remain enforced. The diagonal j=i remains allowed. A partial/incomplete tag is
not hidden; it is not yet identifiable as a complete CC marker at inference.

In additive form, attention computes softmax(QK^T/sqrt(d) + M_native + M_CC)V,
with newly forbidden cells assigned the dtype's most negative finite value. The code
combines masks by preserving the stricter entry to avoid overflow from adding minima.
This changes language-decoder self-attention only, not audio-encoder attention.

This is a **completed multi-token span adaptation**, not an exact replication of a
published atomic speaker-token method. Once the marker is complete, its previous
constituents are hidden; earlier queries within a partial marker remain unchanged.
This query-dependent rule is essential for teacher-forced/cached-decoding consistency.
Masking is active in both training and evaluation for V1. KV-cache positions are absolute;
keys are offset correctly if a native window is used. Batch size is explicitly one.

Speaker tags can influence later ordinary-token hidden states before being hidden.
Therefore history masking does not prove that all information about prior changes has
been erased. Nor does it guarantee better performance.

## Metrics

- WER: (substitutions + deletions + insertions) / reference words, micro-aggregated.
  Normalization lowercases and extracts alphanumeric/apostrophe words; it removes only
  recognized tags. Chronological targets are used for V0–V2; grouped targets for V3–V4.
  Report the order used. This release does not compute permutation-invariant cpWER.
- Boundary count accuracy: exact expected boundary count per recording. For V0–V2,
  this is chronological change-count accuracy; for V3–V4, speaker-block-count accuracy.
  Do not interpret grouped boundary counts as chronological SCCA.
- V2/V4 matched-word speaker error: among exactly matched words in deterministic
  Levenshtein alignment, fraction with an incorrect first-appearance speaker ID.
  It is conditional on lexical matches and **not** DER or a complete speaker-attributed
  WER. Report matched word counts alongside it. Speaker count accuracy is also reported.
- Chronological aligned-boundary TP/FP/FN: a boundary is scored only when both adjacent
  reference words align exactly to adjacent hypothesis words. Raw counts and alignment
  coverage are reported. This is a lexical proxy, not time-based diarization scoring.
- False change at same-speaker splice: did the output insert a speaker change at the
  annotated same-person utterance junction? Uses the same exact-neighbor alignment rule.
  The denominator is alignable splices; coverage against all annotated splices is included.
- Raw outputs and budget/EOS termination are saved. An EOS is not called “correct
  completion” merely because the model emitted it.

For fair interpretation, compare V0 versus V1 to isolate masking. Compare V0 versus V3
or V2 versus V4 to examine ordering, and inspect both transcription and identity metrics.
Use paired conversations when assessing the effect of pause length. Never tune on test.

## Scope limits

Natural within-speaker delivery varies, but the dataset does not control emotion or
verify topic shifts. “Different content” is not presented as an annotated topic-change
benchmark. The corpus is synthetic nonoverlapping read speech; performance does not
establish generalization to spontaneous meetings or overlap. The current corpus is
short-duration. Voxtral's native processor internally segments audio features; using it
must not be described as an unchunked encoder architecture.


## Pretrained baselines (v3)

P0 uses native English ASR with no speaker tags, adapter or custom mask. P1 uses an
audio instruction requesting only a chronological transcript. The normalized reference
for both is the chronological transcript with no structural tags. Neither baseline
receives speaker-count, attribution or false-change scores; those fields are null.
A separate unadapted V0 prompt control requests CC and can receive structural metrics.
All use the same greedy cached bf16 decoder and token budget on identical recordings.
Native transcription and prompted CC differ in input formatting, so their difference
is not attributed solely to fine-tuning. A separate comparison CSV enforces matching
recordings, ordering, base revision, normalization and decoding settings.


## Randomized data protocol (v3)

For C true changes, draw E uniformly from {0,1,2,3} extra utterances in main data.
There are N=C+1+E utterances. Select C positions uniformly among N-1 boundaries
to be changes. Assign 2–3 source identities randomly with no self-transition at
selected changes; other boundaries preserve identity. Condition on all selected
identities occurring. The first-appearance SC numbering is a labeling convention.

Draw all N-1 gaps independently from one shared distribution BEFORE source/identity
selection: probability 0.1 at zero, otherwise Uniform(0,0.5) seconds, quantized to
audio samples. Separate deterministic RNG streams are used. Gap values and the
abstract identity pattern are fixed while finding duration-compatible source audio.
This avoids repeatedly rejecting/resampling gaps in a label-dependent way.

Paired diagnostics draw E from {1,2,3}, select same/change boundary type at random,
then select one eligible boundary. Only that boundary is set to 0/0.5/2/5s in four
matched versions. Both labels occur; conditions explicitly record the intervened
boundary type. A new error metric scores the selected boundary conditional on exact
alignment of neighboring words, with alignment coverage reported. It is not DER.

These choices remove the previous 0.05s change cue and file-index repetition rule.
The 2–3-speaker limit, synthetic splices, within-file silences and source reuse may
still support shortcuts. Audit inserted-gap distributions; randomization is not a
proof of acoustic reliance or absence of memorization. Main/test counts are checked
against the locked spec for every C, including when loading existing data.
