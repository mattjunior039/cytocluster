#!/usr/bin/env bash
# End-to-end smoke run on one slide (run inside a GPU job; see docs/CLUSTER.md).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/slurm/common.sh"
T=(-o run.tag=smoke -o slides.limit=1)
cytocluster manifest "${T[@]}"
cytocluster qc "${T[@]}"
cytocluster detect "${T[@]}" --max-tiles 200
cytocluster crops "${T[@]}"
cytocluster morph "${T[@]}"
cytocluster embed "${T[@]}"
cytocluster batch "${T[@]}" -o batch.method=none
cytocluster cluster "${T[@]}" -o cluster.bootstrap=2
cytocluster rare "${T[@]}"
cytocluster review-build "${T[@]}"
cytocluster info "${T[@]}"
