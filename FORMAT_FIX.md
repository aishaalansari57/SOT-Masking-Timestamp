# Evaluation format fix

Raw boundary count accuracy is preserved. New format_validity_rate and
boundary_count_accuracy_valid_format use ALL scored recordings as denominator;
invalid outputs are failures, not excluded examples. Plain baselines return null.
Legacy results without these fields return null until rescored.

CC validation rejects leading/trailing separators, empty blocks (including
punctuation-only blocks), wrong marker types, unknown/unbalanced brackets, and
empty transcripts. SC validation additionally checks first-appearance numbering,
positive canonical IDs, nonempty labeled blocks, adjacent duplicate labels, and
repeated speaker groups for grouped output. malformed now counts distinct issue
categories. output_format_errors returns their names. Raw text is never repaired.

A marker at a wrong INTERNAL word boundary can be syntactically valid. Neither
raw count accuracy nor valid-format count accuracy proves correct placement.
Boundary precision/recall and alignment coverage are now exposed in summaries
and comparison CSVs. These are conditional on exactly aligned neighboring words.
The grammar validator does not detect every semantic violation or commentary.

Re-score existing completed evaluation output without inference or retraining:

python -m voxstudy.rescore --study "$STUDY" --input "$RESULTS/V0/evaluate" --output "$RESULTS/V0/evaluate-format-fixed"

Use a new destination and repeat for each compared system. The source config,
predictions, checkpoints, and audio are untouched. Manifests and data_lock.json
are required; audio files and GPU are not required for this re-scoring command.
The original generation fingerprint is retained and a separate scoring fingerprint
is added. Comparison rejects different scoring fingerprints.

Changing package code changes its fingerprint. Do not replace code underneath an
active training run or bypass resume's fingerprint guard. Use this package in a
separate directory to re-score old runs. This evaluation fix needs no retraining.
