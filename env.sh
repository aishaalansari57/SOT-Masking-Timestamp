#!/bin/bash
# Shared path/env setup for the Voxtral speaker study on this cluster.
# Source this from the slurm script or an interactive salloc session --
# never run it directly.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Heavy data (audio, generated dataset, HF cache, checkpoints) lives on scratch.
export BASE="${BASE:-$HOME/scratch/aisha-voxtral}"
export LIBRISPEECH_ROOT="${LIBRISPEECH_ROOT:-$HOME/scratch/aisha/data/LibriSpeech}"
export SOURCES="${SOURCES:-$BASE/sources}"
# Paired-pause generation was removed from study.sh/voxstudy.data; this is a
# fresh study directory name so the old pause-era speaker-v3 lock is never reused.
export STUDY="${STUDY:-$BASE/data/speaker-v3-main-only}"
export CACHE="${CACHE:-$BASE/cache}"
export RUNS="${RUNS:-$BASE/runs-main-only}"
export HF_HOME="${HF_HOME:-$CACHE}"
export PAUSE_PER_C="${PAUSE_PER_C:-0}"
export AUDIT_XLSX="${AUDIT_XLSX:-$BASE/manual-audit-main-only.xlsx}"

# Small results/checkpoints-free outputs stay in the repo, next to the code.
export RESULTS="${RESULTS:-$REPO/results}"

export ROOT="${ROOT:-$REPO}"
# The venv (torch+CUDA wheels) is too large for the home/project quota, so it
# lives on scratch; study.sh setup creates it at VENV_DIR instead of ROOT/.venv.
export VENV_DIR="${VENV_DIR:-$BASE/.venv}"
export PYTHON="${PYTHON:-$VENV_DIR/bin/python}"

export SEED="${SEED:-1986}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_XET=1
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONUNBUFFERED=1

mkdir -p "$BASE" "$RESULTS" "$REPO/logs"
