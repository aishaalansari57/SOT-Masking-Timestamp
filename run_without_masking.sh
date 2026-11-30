#!/usr/bin/env bash
# Place beside study.sh, or set ROOT to the extracted project directory.
# Examples:
#   bash run_without_masking.sh setup
#   bash run_without_masking.sh prepare
#   bash run_without_masking.sh pretrained
#   bash run_without_masking.sh train V0
#   bash run_without_masking.sh resume V0
#   bash run_without_masking.sh compare
# All paths/settings can be overridden using environment variables.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ROOT="${ROOT:-$SCRIPT_DIR}"
export LIBRISPEECH_ROOT="${LIBRISPEECH_ROOT:-/content/SOTResearch/data/LibriSpeech}"
export BASE="${BASE:-/content/VoxtralSpeakerStudyV3}"
export SOURCES="${SOURCES:-$BASE/sources}"
export STUDY="${STUDY:-$BASE/data/speaker-v3-main-only}"
export CACHE="${CACHE:-$BASE/cache}"
export RUNS="${RUNS:-/content/drive/MyDrive/VoxtralSpeakerStudyV3/runs-main-only}"
export RESULTS="${RESULTS:-/content/drive/MyDrive/VoxtralSpeakerStudyV3/results-main-only}"
export PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
export SEED="${SEED:-1986}"
export EPOCHS="${EPOCHS:-30}" PATIENCE="${PATIENCE:-3}" MIN_EPOCHS="${MIN_EPOCHS:-3}"
export GRAD_ACCUM="${GRAD_ACCUM:-8}" LR="${LR:-0.0001}" WARMUP="${WARMUP:-200}" RANK="${RANK:-16}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
export TRAIN_PER_C="${TRAIN_PER_C:-1500}" DEV_PER_C="${DEV_PER_C:-200}"
export TEST_PER_C="${TEST_PER_C:-500}" PAUSE_PER_C="${PAUSE_PER_C:-0}"
export AUDIT_PER_GROUP="${AUDIT_PER_GROUP:-2}"
export AUDIT_XLSX="${AUDIT_XLSX:-$BASE/manual-audit-main-only.xlsx}"
export PYTHONUNBUFFERED=1
ACTION="${1:-help}"
VARIANT="${2:-}"
help_text() {
    cat <<'TXT'
Run each stage separately in this order:
  bash run_without_masking.sh setup
  bash run_without_masking.sh prepare
  # Inspect the workbook and sampled audio before training.
  bash run_without_masking.sh pretrained       # P0, P1 and V0 sequentially
  bash run_without_masking.sh train V0        # smoke + train + evaluate best
  bash run_without_masking.sh train V2
  bash run_without_masking.sh train V3
  bash run_without_masking.sh train V4
  bash run_without_masking.sh compare

Other commands:
  sources | data | verify | audit-excel
  pretrained P0|P1|V0|V2|V3|V4
  smoke V0|V2|V3|V4
  resume V0|V2|V3|V4                       # smoke + resume + evaluate best
  evaluate V0|V2|V3|V4

V0 chronological CC; V2 chronological recurring speaker IDs;
V3 speaker-grouped CC; V4 speaker-grouped speaker IDs. V1 is rejected.
Training and testing here use the current 20–30-second dataset, no timestamps.
Resume requires a completed epoch and unchanged code/settings. The existing
checkpoint-finalization interruption limitation is not repaired by this runner.
A rerun of evaluation skips saved predictions. Existing Excel reviews are kept.
Set ROOT if this file is not beside study.sh. Set LIBRISPEECH_ROOT to the
EXTRACTED folder containing train-clean-100, dev-clean and test-clean.
TXT
}
case "$ACTION" in
 help|-h|--help) help_text; exit 0 ;;
 setup|prepare|sources|data|verify|audit-excel|pretrained|smoke|train|resume|evaluate|compare) ;;
 *) echo "Unknown action: $ACTION" >&2; help_text; exit 2 ;;
esac
if [[ "$ACTION" =~ ^(smoke|train|resume|evaluate)$ ]]; then
    [[ "$VARIANT" =~ ^V[0234]$ ]] || { echo 'Choose V0, V2, V3 or V4. Masked V1 is excluded.' >&2; exit 2; }
elif [[ "$ACTION" == pretrained && -n "$VARIANT" ]]; then
    [[ "$VARIANT" =~ ^(P[01]|V[0234])$ ]] || { echo 'Invalid or masked variant.' >&2; exit 2; }
fi
[[ -f "$ROOT/study.sh" ]] || { echo "No study.sh in ROOT=$ROOT. Set ROOT to your extracted project folder." >&2; exit 1; }
cd "$ROOT"
check_drive() {
    local location
    for location in "$BASE" "$SOURCES" "$STUDY" "$CACHE" "$RUNS" "$RESULTS" "$AUDIT_XLSX" "$LIBRISPEECH_ROOT"; do
        if [[ "$location" == /content/drive/* ]]; then
            mountpoint -q /content/drive || { echo 'Mount Google Drive in Colab first.' >&2; exit 1; }
        fi
    done
}
check_python() { [[ -x "$PYTHON" ]] || { echo 'Run setup first.' >&2; exit 1; }; }
check_gpu() {
    "$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available(): raise RuntimeError('Select a CUDA GPU runtime.')
if not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16-capable GPU required.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY
}
pin_revision() {
    # Persist the same base revision across all systems and runtime restarts.
    local revision_file="$RUNS/model-revision.txt"
    mkdir -p "$RUNS"
    if [[ -s "$revision_file" ]]; then
        local saved
        saved="$(cat "$revision_file")"
        if [[ -n "${MODEL_REVISION:-}" && "$MODEL_REVISION" != "$saved" ]]; then
            echo 'MODEL_REVISION differs from the saved study revision. Use a new RUNS directory for a different model.' >&2; exit 1
        fi
        export MODEL_REVISION="$saved"
    else
        export MODEL_REVISION="${MODEL_REVISION:-main}"
        local resolved
        resolved="$("$PYTHON" - <<'PY'
import os
from huggingface_hub import HfApi
print(HfApi().model_info('mistralai/Voxtral-Mini-3B-2507', revision=os.environ['MODEL_REVISION']).sha)
PY
)"
        printf '%s\n' "$resolved" > "$revision_file"
        export MODEL_REVISION="$resolved"
    fi
    echo "Pinned model revision: $MODEL_REVISION"
}
export_excel() {
    if [[ -e "$AUDIT_XLSX" ]]; then
        echo "Preserving existing manual review: $AUDIT_XLSX"
        echo 'Set AUDIT_XLSX to a new filename to export another sample.'
    else
        bash study.sh audit-excel
    fi
}
if [[ "$ACTION" == setup ]]; then
    bash study.sh setup
    exit 0
fi
check_drive
check_python
case "$ACTION" in
 prepare)
    bash study.sh sources
    bash study.sh data
    bash study.sh verify
    export_excel
    ;;
 sources|data|verify) bash study.sh "$ACTION" ;;
 audit-excel) export_excel ;;
 pretrained|smoke|train|resume|evaluate)
    test -s "$STUDY/data_lock.json" || { echo 'Prepare the dataset first.' >&2; exit 1; }
    check_gpu
    pin_revision
    case "$ACTION" in
      pretrained)
        if [[ -n "$VARIANT" ]]; then bash study.sh pretrained "$VARIANT"
        else for v in P0 P1 V0; do bash study.sh pretrained "$v"; done; fi
        ;;
      train|resume)
        bash study.sh smoke "$VARIANT"
        bash study.sh "$ACTION" "$VARIANT"
        bash study.sh evaluate "$VARIANT"
        ;;
      *) bash study.sh "$ACTION" "$VARIANT" ;;
    esac
    ;;
 compare)
    "$PYTHON" -m voxstudy.compare --results \
      "Pretrained-native=$RESULTS/P0/pretrained" \
      "Pretrained-plain=$RESULTS/P1/pretrained" \
      "Pretrained-CC=$RESULTS/V0/pretrained" \
      "Finetuned-CC=$RESULTS/V0/evaluate" \
      "Finetuned-SC=$RESULTS/V2/evaluate" \
      --output "$RESULTS/comparison-chronological"
    "$PYTHON" -m voxstudy.compare --results \
      "Grouped-CC=$RESULTS/V3/evaluate" \
      "Grouped-SC=$RESULTS/V4/evaluate" \
      --output "$RESULTS/comparison-grouped"
    ;;
esac
