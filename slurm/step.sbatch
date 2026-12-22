#!/usr/bin/env bash
# Generic runner: sbatch [resources] slurm/step.sbatch <cytocluster command> [args...]
# Resources/array/dependencies are passed on the sbatch command line by submit_pipeline.sh.
#SBATCH --job-name=cytocluster
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
source "$(dirname "$0")/common.sh" 2>/dev/null || source "${PROJECT:-.}/slurm/common.sh"
# Jobs submitted with --signal=B:USR1@<s> (GPU steps) requeue themselves shortly before the time limit;
# per-slide outputs and embedding chunks make the rerun continue where this one stopped.
trap 'if [[ ${SLURM_RESTART_COUNT:-0} -lt ${MAX_REQUEUE:-3} ]]; then echo "time limit near: requeue ${SLURM_JOB_ID}"; scontrol requeue "${SLURM_JOB_ID}"; fi' USR1
cytocluster "$@" &
pid=$!
while true; do
  wait "$pid"; rc=$?
  kill -0 "$pid" 2>/dev/null || break   # wait returns early when the trap fires
done
exit "$rc"
