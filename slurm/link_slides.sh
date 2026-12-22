#!/usr/bin/env bash
# Reuse finished per-slide outputs of one run tag in another by symlinking them (no copies), so a new tag's
# per-slide steps skip those slides. Run from the project directory:
#   bash slurm/link_slides.sh pilot full            # qc, detect, crops, morph and every embed/<name>
# Only per-slide files are linked; cohort-level outputs (batch, cluster, ...) are always recomputed.
set -euo pipefail
FROM="outputs/$1"; TO="outputs/$2"
[[ -d "$FROM" ]] || { echo "no $FROM" >&2; exit 1; }
n=0
for d in qc detect crops morph $(cd "$FROM" && ls -d embed/* 2>/dev/null); do
  [[ -d "$FROM/$d" ]] || continue
  mkdir -p "$TO/$d"
  for f in "$FROM/$d"/*; do
    b=$(basename "$f")
    [[ -e "$TO/$d/$b" || -L "$TO/$d/$b" ]] && continue
    ln -s "$(cd "$(dirname "$f")" && pwd)/$b" "$TO/$d/$b"; n=$((n+1))
  done
done
echo "linked $n files/dirs from $FROM into $TO"
