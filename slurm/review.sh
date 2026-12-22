#!/usr/bin/env bash
# Start your own review server as a SLURM job and print the SSH tunnel command for your laptop.
#   bash slurm/review.sh [hours=4] [extra cytocluster -o overrides]
# Run it on the login node; it only submits and waits for the job to start.
# Env: REVIEW_DB   your decisions file (default outputs/<tag>/review/reviewers/$USER.sqlite, so the project
#                  owner can merge it with `cytocluster review-merge`)
#      RUN_ARGS    which run to review (default: tag "full", UNI2-h)
#      LOGIN_HOST  address of the login node, for the tunnel command; SBATCH_ACCOUNT; REVIEW_MEM (48G)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CC_NO_ACTIVATE=1 source "$HERE/common.sh" >/dev/null   # paths only; nothing heavy runs on the submit node
HOURS="${1:-4}"; shift || true
read -r -a RUN <<< "${RUN_ARGS:--o run.tag=full -o embed.encoder=uni2h -o embed.fov_um=48 -o embed.name=uni2h_fov48}"
TAG="$(printf '%s\n' "${RUN[@]}" | sed -n 's/^run.tag=//p' | tail -1)"
DIR="$PROJECT/outputs/${TAG:-full}/review/reviewers"
mkdir -p "$DIR" "$HOME/cc_review_logs"
DB="${REVIEW_DB:-$DIR/$USER.sqlite}"
PORT=$(( 20000 + $(id -u) % 20000 ))   # per-user port: several reviewers can share a node
JOB=$(sbatch --parsable ${SBATCH_ACCOUNT:+--account="$SBATCH_ACCOUNT"} --cpus-per-task=4 --mem="${REVIEW_MEM:-48G}" \
  --time="${HOURS}:00:00" --job-name=cc_review -o "$HOME/cc_review_logs/review_%j.out" "$HERE/step.sbatch" \
  review-serve "${RUN[@]}" -o "review.db=$DB" -o "review.port=$PORT" "$@")
echo "job $JOB submitted (${HOURS} h); waiting for a node..."
NODE=""
while [[ -z "$NODE" ]]; do
  sleep 10
  read -r ST NODE <<< "$(squeue -h -j "$JOB" -o '%T %N' 2>/dev/null || true)"
  [[ -z "${ST:-}" ]] && { echo "job $JOB ended; see $HOME/cc_review_logs/review_$JOB.out"; exit 1; }
  [[ "$ST" == RUNNING ]] || NODE=""
done
echo "running on $NODE; loading the review data (about 1-2 min)..."
for _ in $(seq 60); do
  grep -q "open http" "$HOME/cc_review_logs/review_$JOB.out" 2>/dev/null && break
  sleep 5
done
cat <<EOF

Review server ready (job $JOB on $NODE, decisions saved to $DB).
On your laptop, in a NEW terminal window, run and leave open:

  ssh -N -L 8765:localhost:$PORT -J $USER@${LOGIN_HOST:-<login-node>} $USER@$NODE

then open http://localhost:8765 in your browser.
When you are finished:  scancel $JOB      (the job also stops by itself after ${HOURS} h)
EOF
