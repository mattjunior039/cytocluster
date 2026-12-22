#!/usr/bin/env bash
# Sourced by every job. Override any variable in your shell before submitting.
set -euo pipefail
# ROOT is the folder that holds this repository, the data and the conda env.
export ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PROJECT="${PROJECT:-$ROOT/cytocluster}"
export CYTOCLUSTER_ROOT="$ROOT"
export CYTOCLUSTER_ENV="${CYTOCLUSTER_ENV:-$ROOT/envs/cytocluster}"
# Keep model caches in the project folder (home quotas are often small). The HF *token* stays in your private home directory,
# never in the group-readable project folder (see docs/CLUSTER.md, Setup).
export HF_HOME="${HF_HOME:-$PROJECT/models/hf_cache}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
# A HF token file must contain only the token (one "hf_..." line); anything else is sent as an invalid credential.
if [[ -s "$HF_TOKEN_PATH" ]] && ! grep -qxE 'hf_[A-Za-z0-9]+' "$HF_TOKEN_PATH"; then
  echo "WARNING: $HF_TOKEN_PATH is not a bare hf_ token; gated model downloads will fail (docs/CLUSTER.md, Setup)" >&2
fi
export TORCH_HOME="${TORCH_HOME:-$PROJECT/models/torch_cache}"
# Keep every tool cache/config inside the project folder: jobs must not write to $HOME or other shared dirs.
export CC_CACHE="${CC_CACHE:-$PROJECT/.cache}"
export XDG_CACHE_HOME="$CC_CACHE" XDG_CONFIG_HOME="$CC_CACHE/config"
export YOLO_CONFIG_DIR="$CC_CACHE/ultralytics" MPLCONFIGDIR="$CC_CACHE/matplotlib"
export CELLPOSE_LOCAL_MODELS_PATH="$PROJECT/models/cellpose" TRITON_CACHE_DIR="$CC_CACHE/triton"
export NUMBA_CACHE_DIR="$CC_CACHE/numba" PIP_CACHE_DIR="$CC_CACHE/pip" TMPDIR="$CC_CACHE/tmp"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$CELLPOSE_LOCAL_MODELS_PATH" 2>/dev/null || true
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
# The default soft limit (1024 open files) is low for DataLoader workers sharing tensors via file descriptors
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
# ~/.bashrc may prepend an old Anaconda lib dir to LD_LIBRARY_PATH; it shadows system and env libraries
# (it breaks /usr/bin/curl, for one), so drop any anaconda3/miniforge3 lib entries for our jobs.
LD_LIBRARY_PATH="$(printf %s "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE '/(anaconda3|miniforge3)/lib/?$' | grep -v '^$' | paste -sd: - || true)"
export LD_LIBRARY_PATH
umask 007   # outputs are group-readable only
# Keep job temp files in our own space (pip, torch compile, etc. otherwise use /scratch or /tmp). The path must
# be short: multiprocessing/DataLoader workers create AF_UNIX sockets under it (108-char limit), so use $HOME
# rather than the long project path.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export TMPDIR="${CC_TMP_BASE:-$HOME/.cct}/${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
  mkdir -p "$TMPDIR"
  trap 'rm -rf "$TMPDIR"' EXIT
fi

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
