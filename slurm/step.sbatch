#!/usr/bin/env bash
# Generic runner: sbatch [resources] slurm/step.sbatch <cytocluster command> [args...]
# Resources/array/dependencies are passed on the sbatch command line by submit_pipeline.sh.
#SBATCH --job-name=cytocluster
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
source "$(dirname "$0")/common.sh" 2>/dev/null || source "${PROJECT:-.}/slurm/common.sh"
cytocluster "$@"
