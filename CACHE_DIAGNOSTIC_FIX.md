# Cache preflight diagnostic update

The earlier smoke test failed when the maximum difference between full and cached
BF16 logits exceeded 0.3. That single number does not establish a GPU defect or
prove that caching is correct. This update is a diagnostic change, not a confirmed
fix for the reported L40S numerical discrepancy.

Changes:
- Full and cached calls compare the same teacher-forced positions, with explicit
  attention masks and cache positions. The full call only projects the final
  suffix-length + 1 positions, avoiding large audio-prefix vocabulary logits.
- Reports include finite checks, maximum/mean/99th-percentile differences,
  per-position token choices and margins, KL and probability differences.
- If BF16 exceeds 0.3 or disagrees on a token, a temporary FP32 comparison runs
  with TF32 disabled. Original parameter and buffer dtypes are restored afterward.
- BF16 must be finite and agree on every tested next-token choice. For errors
  above 0.3, FP32 must also agree and satisfy allclose(atol=0.001, rtol=0.0001).
  These are conservative smoke-test criteria, NOT GPU-validated universal limits.
- FP32 can require substantially more memory. OOM is recorded as a failure, never
  silently accepted. Run smoke without competing GPU jobs.
- Loss and all populated trainable gradients must be finite; at least one gradient
  must be nonzero. Failures are saved, including initialization failures.
- Training requires an explicit passed status and cache_check=true. Old smoke
  reports must be regenerated. A failed report cannot authorize training.

Run from the updated project directory, with the same STUDY/CACHE/PYTHON settings
as before:

    bash study.sh smoke V0
    bash study.sh train V0

The report is $STUDY/preflight/V0.json. For other unmasked variants substitute V2,
V3 or V4. Use a fresh RUNS directory if an older run's configuration was already
written: the code fingerprint intentionally changed. Do not delete checkpoints
or alter their recorded fingerprints to force a resume.

Interpretation:
- BF16 large, FP32 close, same BF16 argmax: consistent with precision-sensitive
  differences on this short probe; not proof of equivalence for all recordings.
- FP32 fails: investigate cache positions, masks, audio handling and backend.
- BF16 token disagreement: remains blocked even if FP32 is close.
- FP32 OOM: use an otherwise idle GPU with sufficient memory for this diagnostic.

Validation performed for this update: six dependency-free gate/failure-report
unit tests, Python syntax compilation, shell syntax checks and ZIP integrity.
The full Voxtral checkpoint and L40S test were NOT run in this editing environment;
PyTorch is unavailable here. Older validation logs refer to the prior version.
The main-only dataset remains unchanged; paired pause experiments stay disabled.
