#!/usr/bin/env bash
# Continued SSL of CytoFM. Multi-GPU: sbatch --gres=gpu:4 slurm/ssl.sbatch -o run.tag=pilot
#SBATCH --job-name=cc_ssl
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
source "$(dirname "$0")/common.sh" 2>/dev/null || source "${PROJECT:-.}/slurm/common.sh"
NGPU=$(python -c "import torch;print(max(torch.cuda.device_count(),1))")
# resumable: re-submitting continues from outputs/<tag>/ssl/run/checkpoint.pt
torchrun --standalone --nproc_per_node="$NGPU" -m cytocluster.cli ssl "$@"
