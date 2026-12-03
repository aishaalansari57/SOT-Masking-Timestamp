#!/bin/bash
# Full Voxtral speaker-study pipeline (no history masking): setup, dataset
# prep, pretrained baselines, train+evaluate V0/V2/V3/V4, then compare.
# Resubmit after any time limit/preemption -- run_without_masking.sh and
# study.sh both skip finished stages and resume training from the last
# checkpoint.
#SBATCH --job-name=voxtral-speaker
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err
#SBATCH --open-mode=append
#SBATCH --account=aip-lsigal
#SBATCH --mail-user=ahmed.ghuf@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs/slurm

source env.sh

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.11.5

log() { echo "[$(date '+%F %T')] $*" | tee -a logs/progress.log; }

run_stage() {
  local name=$1 rc=0; shift
  log "stage '$name' starting: $*"
  "$@" > >(tee -a "logs/$name.log") 2> >(tee -a "logs/$name.log" >&2) || rc=$?
  if [ "$rc" = 0 ]; then
    log "stage '$name' finished"
  else
    log "stage '$name' FAILED (exit $rc); see logs/$name.log"
    exit 1
  fi
}

stage_audit_excel() {
  local name="$(basename "$AUDIT_XLSX")" dest="$RESULTS/$(basename "$AUDIT_XLSX")"
  if [ ! -e "$AUDIT_XLSX" ]; then
    log "WARNING: no audit workbook at $AUDIT_XLSX after prepare; nothing to copy"
    return
  fi
  cp -f "$AUDIT_XLSX" "$dest"
  log "=================================================================="
  log "READY TO PUSH: $name copied to results/ -- Aisha wants this on"
  log "GitHub so she can verify the prepared data. Push it now:"
  log "  cd $ROOT && git add results/$name && git commit -m 'Add data audit workbook' && git push"
  log "=================================================================="
}

# run_without_masking.sh train always calls study.sh train (never resume), which
# errors out ("Existing completed epochs; use resume.") if a previous attempt already
# finished at least one epoch. Pick train vs. resume based on run state so a resubmit
# after a time limit/preemption continues instead of crashing.
train_or_resume() {
  local variant=$1
  local run="$RUNS/$variant"
  if [ -f "$run/last.json" ]; then
    run_stage "train-$variant" bash run_without_masking.sh resume "$variant"
  else
    run_stage "train-$variant" bash run_without_masking.sh train "$variant"
  fi
}

run_stage setup        bash run_without_masking.sh setup
run_stage prepare      bash run_without_masking.sh prepare
stage_audit_excel
# Skipped: results/P0,P1,V0 pretrained already exist from before the data.py/
# audit_excel.py fix, so their saved code_fingerprint no longer matches the
# current code and this stage refuses to touch them. Re-enable once those are
# either deleted (to regenerate under current code) or confirmed not needed again.
# run_stage pretrained   bash run_without_masking.sh pretrained
train_or_resume V0
train_or_resume V2
train_or_resume V3
train_or_resume V4
run_stage compare      bash run_without_masking.sh compare

log "pipeline complete; results in ${RESULTS#$ROOT/}"
