# Paired-pause experiment removed

The fixed-duration pause search is no longer called. The 0/0.5/2/5-second paired
pause examples are removed, not merely skipped after generation. Nonzero
PAUSE_PER_C is rejected with a clear error. Defaults in both Bash runners and
the notebook are zero. Main data still has randomized 0–0.5-second gaps and
same-speaker repeats; the speaker formats and masking variants are unchanged.

Counts: 6,000 training, 800 development, 4,000 test recordings. All remain 20–30 s.
The fixed 21–25 s base-duration search for pause pairs no longer runs. Main
utterance selection still has its own duration-fitting constraints; removing
pause pairs does not guarantee every possible source collection can fit them.

Use the new study directory; do not edit old locks or delete old data:
export STUDY="$BASE/data/speaker-v3-main-only"
export PAUSE_PER_C=0
bash study.sh data
bash study.sh verify

Existing indexed sources and raw LibriSpeech can be reused. The new study is
regenerated. Script defaults also use new runs/results directories. If your shell
already exports STUDY/RUNS/RESULTS, set them explicitly or use a fresh terminal.
Old training runs remain tied to their original code/configuration fingerprints.

The upload contained run_without_masking.sh calling audit-excel but lacked its
exporter. audit_excel.py and the study.sh dispatch/dependency are restored so the
prepare command can finish. Historical pause-scoring helpers remain for analysis,
but this release refuses to load paired-pause datasets for training/evaluation.
