# Source validation

The normal `bash study.sh sources` command now requires the full standard
train-clean-100, dev-clean and test-clean inventories: 28539, 2703 and 2620
recordings respectively. Counts are from the OpenSLR dataset card:
https://huggingface.co/datasets/openslr/librispeech_asr/blob/main/README.md

Before publishing any manifests, indexing checks all three splits for:
- nonempty lexical transcripts, with filename/line-number errors;
- valid LibriSpeech utterance IDs and corresponding audio files;
- readable 16-kHz mono audio metadata and positive frame counts;
- no orphan FLAC files without transcripts;
- expected recording totals, duplicate IDs, and speaker leakage;
- agreement with any existing manifests.

source_audit.json records actual/expected counts and speaker totals. Counts and
pairing detect ordinary incomplete extractions, but cannot prove official file
identity or byte integrity. Archive checksums/full waveform decoding are not
performed. An I/O failure during final writes can still leave partial output;
validation failures occur before any output manifests are written.

The existing check_sources() also rejects blank/nonlexical transcript text and
nonpositive/noninteger num_samples when reading previously created manifests.

For intentional tiny datasets only, explicitly opt out of standard subset totals:
python -m voxstudy.data sources --librispeech-root "$LIBRISPEECH_ROOT" --sources "$SOURCES" --allow-partial

All other validations remain active. This option is not used by study.sh.
No re-generation or training is required merely to validate source data.
As with every code edit, the code fingerprint changes; do not replace code in
an active/resumable training directory without preserving its original version.
