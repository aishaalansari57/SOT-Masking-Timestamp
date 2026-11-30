# Voxtral speaker study v3 — randomized boundaries

This release removes the known inserted-gap and index-parity cues in v1/v2, fixes the
per-C main-test count bug, and retains pretrained baselines and all five model variants.
**Generate a NEW study and train NEW adapters.** Do not reuse old conversations or resume
old adapters as if they were trained on this new protocol. Raw LibriSpeech can be reused.

## What is random now?

- Gap draws do not inspect speaker identity. At EVERY utterance boundary, including both
  same-speaker and changed-speaker boundaries, draw 10% probability of zero added silence;
  otherwise draw uniformly between 0 and 0.5 seconds, rounded to 16-kHz sample precision.
- Draw 0, 1, 2 or 3 extra same-speaker utterances uniformly per main conversation.
  There is no even/odd example-index rule and no fixed one-repeat pattern.
- For exact C, select the C change locations uniformly among the available utterance
  boundaries. Other boundaries retain the same identity. Thus same-speaker runs can have
  two or more utterances and can occur in several places.
- Choose 2–3 distinct actual people and randomly assign speakers at real change points,
  conditioned on all chosen people occurring. No prescribed A→B→C prefix is imposed.
- Gaps, structure and source selection use separate deterministic random streams per
  example. Failed duration fits resample source utterances, not gap values or the drawn
  abstract speaker-change pattern. An infeasible plan fails explicitly; there is no
  silent crop, timing relaxation or schedule replacement.
- All variants reuse exactly the same rendered data. Training order is reshuffled per
  epoch. Seed 1986 makes generation reproducible; it does not fix one speaker pattern.

This removes the known cues; it does NOT prove that a model cannot memorize examples or
find other synthetic-data shortcuts. Source duration filtering, the 2–3-person limit,
nonoverlap, natural file-edge silence and source reuse within a split remain. With only
two people, identities must alternate at true change points; that is a constraint of the
task, not a fixed person-order rule. SC1 still denotes first appearance by definition.
The added gap distribution is short enough to keep high-C conversations within 30 s.

## Matched pause diagnostics

For each of 100 base conversations per C, randomly choose whether to intervene at a
SAME-speaker or a CHANGED-speaker boundary, then randomly select such a boundary.
Render four versions with 0, 0.5, 2 and 5 s at that one boundary. Every other waveform,
utterance order and inserted gap remains identical within the group.

Both identity outcomes therefore occur in this diagnostic design; a long pause is not
reserved for the same-speaker class. These fixed diagnostic durations are NOT a training
schedule. The 2/5 s values test pause-duration extrapolation. Paired examples have 1–3
extra utterances to ensure both boundary types exist. A 21–25 s base plan reserves room
so that all four final recordings remain within 20–30 s.

Paired conditions are named `pause_same_0`, `pause_change_0`, etc. Their approximate
same/change balance is random, not forced by file index. `matched-pauses.json` and the
selected-boundary metric preserve paired identity. Do not treat the four versions as
independent recordings in uncertainty estimates.

## What is deliberately held fixed?

| Split | Changes | Per C | Recordings |
|---|---|---:|---:|
| Train | C2–C5 | 1,500 | 6,000 |
| Dev | C2–C5 | 200 | 800 |
| Main test | C2–C9 | 500 | 4,000 |
| Paired pause test | C2–C9 | 100 base groups × 4 | 3,200 |

C means chronological speaker changes, not distinct people. All recordings are 20–30 s,
16-kHz mono, nonoverlapping concatenated natural LibriSpeech recordings. Source speakers
are disjoint across splits. Utterances cannot repeat within a conversation but can be
reused across conversations within a split. No artificial voice conversion, verified
topic-change labels, absolute/delta timestamps or 60–150 s data are implemented.
`topic_change_verified` remains false; different content is not an annotated topic shift.

## Model variants and pretrained baselines

| Name | Weights / targets | History mask |
|---|---|---|
| P0 | Original Voxtral, native English plain transcription | Off |
| P1 | Original Voxtral, plain-transcription instruction | Off |
| Pretrained V0 | Original Voxtral, chronological CC instruction | Off |
| V0 | LoRA, chronological CC | Off |
| V1 | LoRA, chronological CC | On |
| V2 | LoRA, chronological recurring SC IDs | Off |
| V3 | LoRA, text grouped by speaker, CC between groups | Off |
| V4 | LoRA, text grouped by speaker, SC IDs on groups | Off |

Input audio always stays chronological. V3/V4 change the target order only. Speaker IDs
reset per conversation and follow first appearance; returning people reuse their IDs.
Grouped CC count is K−1 speaker-block boundaries, not chronological C. All pretrained
commands explicitly disable masking, including `pretrained V1` (unlike the old v1 bug).

Base model: `mistralai/Voxtral-Mini-3B-2507`. Audio encoder, projector, original embeddings
and original model weights are frozen. Rank-16 LoRA trains language attention and MLP
projections. No new vocabulary or position extension is added. V1 masks completed
multi-token CC spans during training AND inference, preserving the diagonal. This is
an adaptation of atomic-token history masking, not an exact reproduction; see METHODS.

## Running

Extract this ZIP into `/content/`. Open `Voxtral_Speaker_Experiments.ipynb`, or follow
`RUN_COMMANDS.txt`. Each experiment has its own cell/command. Avoid Run All through
training and resume alternatives.

```bash
cd /content/voxtral-speaker-study-v3
export BASE=/content/VoxtralSpeakerStudyV3
export LIBRISPEECH_ROOT=/content/SOTResearch/data/LibriSpeech
# Edit LIBRISPEECH_ROOT to your existing extracted train-clean-100/dev-clean/test-clean.
bash study.sh setup
bash study.sh sources
bash study.sh data
bash study.sh audit
```

`sources` indexes existing FLACs; it does not download LibriSpeech. Do not copy old
Whisper JSONLs into this package. All dataset and protocol checks run before training.
Defaults use fresh v3 paths. Model weights/processors are downloaded from Hugging Face.
Setup installs CUDA 12.8 PyTorch in a local .venv; a compatible driver/GPU is required.

```bash
bash study.sh pretrained P0
bash study.sh pretrained V0       # Same CC prompt, unadapted weights.
bash study.sh smoke V0
bash study.sh train V0
bash study.sh evaluate V0
# Repeat smoke/train/evaluate separately for V1, V2, V3, V4.
bash study.sh compare             # Completed P0, V0 and V1 evaluations.
```

Resolve/export one `MODEL_REVISION` for all variants; the notebook and command guide
show how. Defaults: batch 1, accumulation 8, LR 1e-4, up to 200 warmup optimizer steps,
linear decay, max 30 epochs, minimum 3, patience 3, bf16, SDPA, greedy evaluation with
2,048-token budget. LR is an initial LoRA setting, not a validated optimum.

GPU smoke checks the real 3B template, loss/backward, adapter gradients, cached/full
logits and short generation without updating a saved adapter. It is mandatory before
training and is not a quality evaluation. Full 3B GPU inference/training was NOT run in
the CPU delivery environment. Do not infer L4 speed/memory guarantees from CPU tests.

## Resume, results and storage

`bash study.sh resume V1` resumes after the last COMPLETE epoch. EPOCHS is the original
total target; keep the full original configuration on resume. If epoch 1 never completed,
rerun train. An early-stopped run does not restart under resume. Code/config fingerprints
prevent silent mid-run changes. Use old code to resume old experiments, or start fresh v3.

A checkpoint is saved once after train + full generated dev evaluation. Only best and
last are retained, including adapter, optimizer, scheduler and RNG state. Checkpoint hashes
are verified. Only load training.pt files you trust. Evaluation uses the best dev-WER
checkpoint; WER selection does not directly optimize speaker attribution. Dev generation
may take longer than an epoch's training. Drive Trash is not emptied automatically.

Each prediction is flushed to JSONL with raw text, reference, token IDs, time, stop reason
and metrics. Rerunning identical evaluation skips completed IDs and retries failures.
Incomplete coverage exits with an error after saving the partial summary. A budget hit
is recorded. EOS by itself is not proof of complete audio transcription.

`compare` produces C2–C9 CSV columns and main/paired-condition rows. It requires identical
recording selections, model revision, code/runtime, reference order and decoding settings.
P0/P1 speaker metrics are null, not zero. Native ASR versus SOT changes prompt and training;
pretrained V0 versus trained V0 controls the CC instruction. V0 versus V1 isolates masking.
Grouped WER uses grouped references and must not be treated as the same chronological task.

Override BASE, STUDY, SOURCES, RUNS, RESULTS, CACHE, PYTHON if needed. Conversation audio
paths are relative to STUDY. Copy the ENTIRE study, including data_lock.json, spec.json,
manifests/ and audio/, when moving machines. Source JSONLs are only required for generation.
Use local audio for faster access; mount Drive before directing outputs there. Copy
checkpoints when training is idle, not while they are written or pruned.

Logs: the shell prints the exact filename. In another terminal:

```bash
tail -n 50 -F /exact/printed/log/file.log
# In a different terminal:
watch -n 2 nvidia-smi
```

## Audits and validation

`audit.json` includes counts, schedule diversity, repeated/returning speakers, extra
utterance counts, and separate same/change inserted-gap histograms, means, zero rates
and descriptive gap-only rank AUC for main examples. Around 0.5 means no monotonic gap
signal in that sample; it is NOT a proof against every shortcut. Natural within-file
silence is not measured. Pair diagnostics are excluded from this main-gap audit.

`bash study.sh verify` also hashes all audio (slow on Drive). The loader verifies every
main per-C and paired count, including when resuming/reusing a dataset. The count fix
uses distinct split/job variables and regression tests with unequal main/pause counts.

32 CPU checks passed, including gap-distribution simulations, random schedule diversity,
end-to-end source indexing/rendering/relocation, correct split selection, count regression,
mask/cache parity on a tiny real Voxtral model, LoRA gradients/save-load and checkpoint
integrity. Real processor assets were checked separately; no full weights were evaluated.
Evidence is in validation/. Run your GPU preflights before committing to full training.

References for the pinned runtime:
- https://huggingface.co/mistralai/Voxtral-Mini-3B-2507
- https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/voxtral
