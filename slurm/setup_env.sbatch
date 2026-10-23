#!/usr/bin/env bash
# One-time environment build as a batch job (the submit node must not be used for conda builds).
#   cd $PROJECT && sbatch slurm/setup_env.sbatch && tail -f logs/setup_env_<jobid>.out
#SBATCH --job-name=setup_env
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
bash "${SLURM_SUBMIT_DIR:-.}/scripts/setup_env.sh"
