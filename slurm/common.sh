#!/usr/bin/env bash
# Sourced by every job. Override any variable in your shell before submitting.
set -euo pipefail
export ROOT="${ROOT:-/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill}"
export PROJECT="${PROJECT:-$ROOT/cytocluster}"
export CYTOCLUSTER_ROOT="$ROOT"
export CYTOCLUSTER_ENV="${CYTOCLUSTER_ENV:-$ROOT/envs/cytocluster}"
# Keep model caches on DartFS (home quota is small). The HF *token* stays in your private home directory,
# never in the group-readable project folder (see docs/HPC.md §0).
export HF_HOME="${HF_HOME:-$PROJECT/models/hf_cache}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export TORCH_HOME="${TORCH_HOME:-$PROJECT/models/torch_cache}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
umask 007   # outputs are group-readable only

# Find a working conda: $CONDA_SH, then a Miniforge/Anaconda install under $ROOT, then one already on PATH.
cc_conda_init() {
  local c
  for c in "${CONDA_SH:-}" "$ROOT/miniforge3/etc/profile.d/conda.sh" "$ROOT/anaconda3/etc/profile.d/conda.sh"; do
    if [[ -n "$c" && -f "$c" ]]; then set +u; source "$c"; set -u; return 0; fi
  done
  if command -v conda >/dev/null 2>&1; then set +u; eval "$(conda shell.bash hook)"; set -u; return 0; fi
  return 1
}
if [[ -z "${CC_NO_ACTIVATE:-}" ]] && cc_conda_init && [[ -d "$CYTOCLUSTER_ENV" ]]; then
  set +u; conda activate "$CYTOCLUSTER_ENV"; set -u
fi
cd "$PROJECT"
echo "[$(date +%F' '%T)] host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} gpu=${CUDA_VISIBLE_DEVICES:-none}"
