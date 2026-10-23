#!/usr/bin/env bash
# Sourced by every job. Override any variable in your shell before submitting.
set -euo pipefail
export ROOT="${ROOT:-/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill}"
export PROJECT="${PROJECT:-$ROOT/cytocluster}"
export CYTOCLUSTER_ROOT="$ROOT"
export CYTOCLUSTER_ENV="${CYTOCLUSTER_ENV:-$ROOT/envs/cytocluster}"
# Keep model caches on DartFS (home quota is small); gated HF weights need `huggingface-cli login` once.
export HF_HOME="${HF_HOME:-$PROJECT/models/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$PROJECT/models/torch_cache}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
umask 007   # outputs are group-readable only

if [[ -f "$ROOT/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "$ROOT/anaconda3/etc/profile.d/conda.sh"
  conda activate "$CYTOCLUSTER_ENV"
fi
cd "$PROJECT"
echo "[$(date +%F' '%T)] host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} gpu=${CUDA_VISIBLE_DEVICES:-none}"
