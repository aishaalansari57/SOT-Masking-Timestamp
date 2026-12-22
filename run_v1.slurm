#!/bin/bash
# V1 (chronological CC + history masking): smoke, train, evaluate.
# run_without_masking.sh rejects V1, so this calls study.sh directly.
# Resubmit after any time limit/preemption: training resumes from the last
# complete epoch and evaluation skips saved predictions. --dependency=singleton
# means extra copies submitted up front wait and run one after another.
#SBATCH --job-name=voxtral-V1
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err
#SBATCH --open-mode=append
#SBATCH --dependency=singleton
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

source env.sh

module load StdEnv/2023 gcc/12.3 cuda/13.2 arrow/23.0.1 python/3.11.5

# Same pinned model and schedule as V0/V2/V3/V4, so V0 vs V1 isolates masking.
# Set explicitly so nothing exported in the submitting shell changes the run
# config (resume refuses a changed config).
export MODEL_REVISION="3060fe34b35ba5d44202ce9ff3c097642914f8f3"
export EPOCHS=30 MIN_EPOCHS=3 PATIENCE=3 SEED=1986
export GRAD_ACCUM=8 LR=0.0001 WARMUP=200 RANK=16 MAX_NEW_TOKENS=2048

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

# evaluate writes summary.json even when partial, so check coverage too.
summary="$RESULTS/V1/evaluate/summary.json"
if [ -f "$summary" ] && "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["coverage"] != 1)' "$summary"; then
  log "V1 already fully evaluated; nothing to do (${summary#$ROOT/})"
  exit 0
fi

# study.sh train errors out once an epoch has completed; resume needs one.
if [ -f "$RUNS/V1/last.json" ]; then action=resume; else action=train; fi

run_stage smoke-V1     bash study.sh smoke V1
run_stage train-V1     bash study.sh "$action" V1
run_stage evaluate-V1  bash study.sh evaluate V1

log "V1 complete; results in ${RESULTS#$ROOT/}/V1/evaluate"
