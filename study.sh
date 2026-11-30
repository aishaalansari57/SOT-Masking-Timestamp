#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
BASE="${BASE:-/content/VoxtralSpeakerStudyV3}"
STUDY="${STUDY:-$BASE/data/speaker-v3-main-only}"
SOURCES="${SOURCES:-$BASE/sources}"
RUNS="${RUNS:-$BASE/runs-main-only}"
RESULTS="${RESULTS:-$BASE/results-main-only}"
CACHE="${CACHE:-$BASE/cache}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PYTHON="${PYTHON:-$VENV_DIR/bin/python}"
ACTION="${1:-help}"
VARIANT="${2:-}"
mkdir -p "$BASE/logs"
LOG="$BASE/logs/$ACTION-${VARIANT:-data}-$(date -u +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$LOG") 2>&1
printf 'Stage: %s\nStudy: %s\nLog: %s\n' "$ACTION" "$STUDY" "$LOG"
case "$ACTION" in
 setup)
   # torch==2.8.0+cu128 isn't built for this cluster; the Alliance wheelhouse's
   # closest computecanada build (2.7.1, --no-index) is used instead, the same
   # way old/install.sh pins its dependencies.
   virtualenv --no-download "$VENV_DIR"
   "$PYTHON" -m pip install --no-index --upgrade pip
   "$PYTHON" -m pip install --no-index torch==2.7.1
   "$PYTHON" -m pip install -r requirements.txt
   "$PYTHON" -m unittest discover -s test -v
   ;;
 sources)
   : "${LIBRISPEECH_ROOT:?Set LIBRISPEECH_ROOT to the existing folder containing train-clean-100, dev-clean, test-clean}"
   "$PYTHON" -m voxstudy.data sources --librispeech-root "$LIBRISPEECH_ROOT" --sources "$SOURCES"
   ;;
 data)
   args=()
   if [[ -n "${LIBRISPEECH_ROOT:-}" ]]; then args+=(--librispeech-root "$LIBRISPEECH_ROOT"); fi
   "$PYTHON" -m voxstudy.data prepare --sources "$SOURCES" --study "$STUDY" \
     --seed "${SEED:-1986}" --train-per-c "${TRAIN_PER_C:-1500}" --dev-per-c "${DEV_PER_C:-200}" \
     --test-per-c "${TEST_PER_C:-500}" --pause-per-c "${PAUSE_PER_C:-0}" "${args[@]}"
   ;;
 audit-excel)
   "$PYTHON" -m voxstudy.audit_excel --study "$STUDY" --output "${AUDIT_XLSX:-$BASE/manual-audit-main-only.xlsx}" --per-group "${AUDIT_PER_GROUP:-2}" --seed "${SEED:-1986}"
   ;;
 audit) "$PYTHON" -m voxstudy.data audit --study "$STUDY" ;;
 verify) "$PYTHON" -m voxstudy.data audit --study "$STUDY" --verify-audio ;;
 tests) "$PYTHON" -m unittest discover -s test -v ;;
 compare)
   "$PYTHON" -m voxstudy.compare --results "Pretrained-native=$RESULTS/P0/pretrained" \
     "SOT-CC=$RESULTS/V0/evaluate" "SOT-history-mask=$RESULTS/V1/evaluate" --output "$RESULTS/comparison"
   ;;
 smoke|train|resume|evaluate|pretrained)
   if [[ "$ACTION" == pretrained ]]; then
     VARIANT="${VARIANT:-P0}"
     [[ "$VARIANT" =~ ^(V[0-4]|P[01])$ ]] || { echo 'Choose P0, P1 or V0–V4.'; exit 1; }
   else
     [[ "$VARIANT" =~ ^V[0-4]$ ]] || { echo 'Choose V0–V4; P0/P1 are pretrained-only.'; exit 1; }
   fi
   common=(--study "$STUDY" --variant "$VARIANT" --run "$RUNS/$VARIANT" --cache "$CACHE" --revision "${MODEL_REVISION:-main}" --max-new-tokens "${MAX_NEW_TOKENS:-2048}")
   case "$ACTION" in
     smoke)
       "$PYTHON" -m voxstudy.run smoke "${common[@]}" --output "$STUDY/preflight/$VARIANT.json"
       ;;
     train|resume)
       args=()
       [[ "$ACTION" != resume ]] || args+=(--resume)
       "$PYTHON" -m voxstudy.run train "${common[@]}" "${args[@]}" --epochs "${EPOCHS:-30}" \
         --patience "${PATIENCE:-3}" --min-epochs "${MIN_EPOCHS:-3}" --grad-accum "${GRAD_ACCUM:-8}" \
         --lr "${LR:-0.0001}" --warmup "${WARMUP:-200}" --rank "${RANK:-16}" --seed "${SEED:-1986}"
       ;;
     evaluate|pretrained)
       args=()
       [[ "$ACTION" != pretrained ]] || args+=(--pretrained)
       "$PYTHON" -m voxstudy.run evaluate "${common[@]}" "${args[@]}" --output "$RESULTS/$VARIANT/$ACTION"
       ;;
   esac
   ;;
 *)
   echo 'Usage: bash study.sh {setup|sources|data|audit|verify|tests}'
   echo '       bash study.sh {smoke|pretrained|train|resume|evaluate} V0|V1|V2|V3|V4'
   echo 'Pretrained: bash study.sh pretrained P0 (native ASR), P1 (plain instruction), V0 (CC instruction)'
   echo 'Compare: bash study.sh compare'
   echo 'V0 chronological CC; V1 chronological CC + historical masking; V2 chronological recurring IDs'
   echo 'V3 speaker-grouped CC; V4 speaker-grouped recurring IDs'
   ;;
esac
