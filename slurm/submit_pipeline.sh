#!/usr/bin/env bash
# Submit the pipeline as dependent SLURM jobs.
#   bash slurm/submit_pipeline.sh <phase> [extra cytocluster args, e.g. -o run.tag=pilot -o slides.limit=10]
# Phases (run in order; each phase waits for the previous one *within* the call):
#   prep    : manifest -> qc[array] -> detect[array,GPU] -> crops[array] -> morph[array] + labels
#   deteval : detector comparison on GT slides (run before `prep` on the full cohort)
#   bench   : encoder benchmark (GPU)
#   ssl     : embed base CytoFM[array] -> curate -> ssl (GPU, long)
#   cluster : embed[array, final encoder] -> batch -> cluster -> rare + name(GPU) + atypia(GPU) -> review-build
#   post    : the `cluster` phase without embed (re-run clustering on existing embeddings)
#   recluster: `post` without batch (cluster -> rare + name -> review-build)
#   relabel : cluster -> name -> review-build, keeping rare scores (rare uses L1 only; use after L2-only changes).
#             RARE_JOB=<jobid> makes review-build also wait for a still-running rare job.
#   review  : name -> review-build (resume after cluster + rare are done)
#   atypia  : atypia probe(GPU) -> review-build (needs embed + cluster done; RARE_JOB as for relabel)
#   slides  : review-slides -> review-map (slide-by-slide tables + thumbnails; every review-build above is followed by it)
#   map     : review-map only (UMAP for the review app's Map tab; needs review-slides done)
#   map3d   : review-map --only-3d (adds the 3-D layout to an existing map, keeping the 2-D one)
#   all     : prep -> bench -> cluster  (SSL is submitted separately; it takes days)
# Env: AFTER=<jobid[:jobid]> makes the phase's first job wait for those jobs; EMBED_CPUS/EMBED_MEM (8/48G) per
#      embed task; BATCH_TIME (24:00:00); BATCH_MEM (default 64G) for
#      the batch step (combined embeddings, e.g. embed.name=cytofm+uni2h_fov48, need ~128G); BIG_MEM sets
#      cluster/rare/review-build memory (defaults 128G/128G/96G; use 256G for the full cohort).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/common.sh"
mkdir -p "$PROJECT/logs"
PHASE="${1:-}"; shift || true
ARGS=("$@")
N_SLIDES="${N_SLIDES:-$(python - "${ARGS[@]}" <<'PY'
import sys, pandas as pd
from cytocluster.config import load_config
ov=[a for i,a in enumerate(sys.argv[1:]) if i>0 and sys.argv[i] in ("-o","--override")]
cfg=load_config(None, ov)
try:
    n=len(pd.read_parquet(f"{cfg.paths.outputs}/manifest/manifest.parquet"))
except Exception: n=200
if cfg.slides.include: n=min(n,len(cfg.slides.include))
if cfg.slides.limit: n=min(n,int(cfg.slides.limit))
print(n)
PY
)}"
ARRAY_CPU="0-$(( N_SLIDES < 50 ? N_SLIDES-1 : 49 ))%50"   # tasks round-robin over slides
# GPU: gpuq is small, gpu_preempt has idle cards but an 8 h limit and may requeue a task. Per-slide outputs are
# skipped when present and embed checkpoints every embed.chunk_cells, so a requeued task (preempted, or
# self-requeued 10 min before the limit, at most MAX_REQUEUE=3 times) loses little work.
GPU_TASKS="${GPU_TASKS:-32}"; GPU_MAX="${GPU_MAX:-8}"                 # array size / max concurrent (be polite)
ARRAY_GPU="0-$(( N_SLIDES < GPU_TASKS ? N_SLIDES-1 : GPU_TASKS-1 ))%$GPU_MAX"
GPU_PARTITION="${GPU_PARTITION:-gpuq,gpu_preempt}"
GPU="--partition=$GPU_PARTITION --gres=gpu:1 --requeue --signal=B:USR1@600"   # step.sbatch requeues before the limit
GPU_TIME="${GPU_TIME:-8:00:00}"
ACCT=${SBATCH_ACCOUNT:+--account=$SBATCH_ACCOUNT}
CL_MEM="${BIG_MEM:-128G}"; RV_MEM="${BIG_MEM:-96G}"
# ViT-H embedding is GPU-bound with 3 loader workers; 3-4 CPUs per task lets GPU_MAX=8 tasks fit the 32-CPU cap
EMBED_CPUS="${EMBED_CPUS:-8}"; EMBED_MEM="${EMBED_MEM:-48G}"
BATCH_TIME="${BATCH_TIME:-24:00:00}"     # the batch transform reads every raw embedding (~400 GB for UNI2-h at 66M cells)

sub() {  # sub <dep jobid or ""> <sbatch opts...> -- <cytocluster cmd...>
  local dep="$1"; shift; local opts=()
  while [[ "$1" != "--" ]]; do opts+=("$1"); shift; done; shift
  local d=${dep:+--dependency=afterok:$dep}
  sbatch --parsable $ACCT $d "${opts[@]}" --job-name="cc_$1" "$HERE/step.sbatch" "$@" "${ARGS[@]}"
}

prep() {
  local j0 j1 j2 j3 j4
  j0=$(sub "${1:-}" --cpus-per-task=4 --mem=8G --time=4:00:00 -- manifest)
  j1=$(sub "$j0" --array="$ARRAY_CPU" --cpus-per-task=4 --mem=16G -- qc)
  # detect is GPU-bound (~1 CPU busy, <3 GB RSS); 4 CPUs lets 8 tasks fit the free account's 32-CPU cap
  j2=$(sub "$j1" $GPU --array="$ARRAY_GPU" --cpus-per-task=4 --mem=24G --time=$GPU_TIME -- detect)
  j3=$(sub "$j2" --array="$ARRAY_CPU" --cpus-per-task=4 --mem=16G -- crops)
  j4=$(sub "$j3" --array="$ARRAY_CPU" --cpus-per-task=4 --mem=16G -- morph)
  j5=$(sub "$j3" --cpus-per-task=4 --mem=32G -- labels)
  echo "$j4:$j5"
}
bench() { sub "${1:-}" $GPU --cpus-per-task=8 --mem=64G --time=$GPU_TIME -- bench; }
cluster() {
  local e
  e=$(sub "${1:-}" $GPU --array="$ARRAY_GPU" --cpus-per-task=$EMBED_CPUS --mem=$EMBED_MEM --time=$GPU_TIME -- embed)
  post "$e"
}
post() {  # everything after embedding; re-runnable on its own
  local b
  b=$(sub "${1:-}" --cpus-per-task=8 --mem="${BATCH_MEM:-64G}" --time=$BATCH_TIME -- batch)
  recluster "$b"
}
rbuild() {  # review-build -> review-slides (per-slide tables + thumbnails; must follow every rebuild) -> review-map
  local v
  v=$(sub "${1:-}" --cpus-per-task=16 --mem=$RV_MEM --time=6:00:00 -- review-build)
  s=$(sub "$v" --cpus-per-task=8 --mem=32G --time=1:00:00 -- review-slides)   # full cohort: ~6 min, 17 GB
  mapjob "$s"
}
mapjob() { sub "${1:-}" --cpus-per-task=24 --mem=96G --time=4:00:00 -- review-map; }
recluster() {  # cluster -> rare + name -> review-build on the existing batch-corrected embeddings
  local c r n a
  # short limits + modest memory let the backfill scheduler start these much sooner on the free account
  c=$(sub "${1:-}" --cpus-per-task=24 --mem=$CL_MEM --time=12:00:00 -- cluster)
  r=$(sub "$c" --cpus-per-task=24 --mem=$CL_MEM --time=8:00:00 -- rare)
  n=$(sub "$c" $GPU --cpus-per-task=8 --mem=64G --time=$GPU_TIME -- name)
  a=$(sub "${1:-}" $GPU --cpus-per-task=8 --mem=96G --time=$GPU_TIME -- atypia)  # raw embeddings only
  rbuild "$r:$n:$a"
}
relabel() {
  local c n
  c=$(sub "${1:-}" --cpus-per-task=24 --mem=$CL_MEM --time=12:00:00 -- cluster)
  n=$(sub "$c" $GPU --cpus-per-task=8 --mem=64G --time=$GPU_TIME -- name)
  rbuild "$n${RARE_JOB:+:$RARE_JOB}"
}
review() {
  local n
  n=$(sub "${1:-}" $GPU --cpus-per-task=8 --mem=64G --time=$GPU_TIME -- name)
  rbuild "$n"
}
atypiaphase() {
  local a
  a=$(sub "${1:-}" $GPU --cpus-per-task=8 --mem=96G --time=$GPU_TIME -- atypia)
  rbuild "$a${RARE_JOB:+:$RARE_JOB}"
}
sslphase() {
  local e c
  e=$(sub "${1:-}" $GPU --array="$ARRAY_GPU" --cpus-per-task=8 --mem=48G --time=$GPU_TIME -- embed -o embed.encoder=cytofm)
  c=$(sub "$e" --cpus-per-task=24 --mem=192G -- curate)
  sbatch --parsable $ACCT --dependency=afterok:"$c" "$HERE/ssl.sbatch" "${ARGS[@]}"
}

case "$PHASE" in
  prep)    prep "${AFTER:-}" ;;
  deteval) sub "" $GPU --cpus-per-task=8 --mem=48G --time=$GPU_TIME -- detect-eval ;;
  bench)   bench "${AFTER:-}" ;;
  ssl)     sslphase "${AFTER:-}" ;;
  cluster) cluster "${AFTER:-}" ;;
  post)    post "${AFTER:-}" ;;
  recluster) recluster "${AFTER:-}" ;;
  relabel) relabel "${AFTER:-}" ;;
  review)  review "${AFTER:-}" ;;
  atypia)  atypiaphase "${AFTER:-}" ;;
  slides)  s=$(sub "${AFTER:-}" --cpus-per-task=8 --mem=$RV_MEM --time=3:00:00 -- review-slides); mapjob "$s" ;;
  map)     mapjob "${AFTER:-}" ;;
  map3d)   sub "${AFTER:-}" --cpus-per-task=24 --mem=96G --time=4:00:00 -- review-map --only-3d ;;
  all)     j=$(prep "${AFTER:-}"); j=$(bench "$j"); cluster "$j" ;;
  *) sed -n 2,20p "$0"; exit 1 ;;
esac
echo "submitted; monitor with: squeue -u \$USER ; logs in $PROJECT/logs/"
