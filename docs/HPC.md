# Running CytoCluster on Discovery

All paths are relative to `$ROOT=/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill`. The same folder is mounted on the Mac at `/Volumes/VaickusL-nb/...`, and `cytocluster` detects whichever root exists. You can override it with `CYTOCLUSTER_ROOT`.

## 0. One-time setup
The submit node is for `sbatch`/`squeue` only. The environment build runs as a batch job.
```bash
ssh <netid>@discovery8.dartmouth.edu
export ROOT=/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill
cd $ROOT/cytocluster && mkdir -p logs

# 1. Hugging Face token -> your private home dir (never the shared project folder). Paste ONLY the hf_... token
#    at the hidden prompt, then press Enter. The file must contain the bare token and nothing else.
mkdir -p ~/.cache/huggingface && chmod 700 ~/.cache/huggingface
read -rs -p "HF token: " T && printf '%s' "$T" > ~/.cache/huggingface/token && unset T && chmod 600 ~/.cache/huggingface/token; echo
grep -qxE 'hf_[A-Za-z0-9]+' ~/.cache/huggingface/token && echo "token file ok" || echo "token file malformed"

# 2. Build the env + download UNI2-h / Virchow2 / CONCH weights (~30-60 min, CPU job)
sbatch slurm/setup_env.sbatch                          # add --export=ALL,REBUILD=1 to rebuild from scratch
squeue --me                                            # wait until it disappears
tail -n 40 logs/setup_env_*.out    # expect "faiss + torch coexist ok", "HF user: ...", three "-> <path>" lines, "setup done"
```
- Conda provides only Python 3.11. Everything else is pip-installed: torch/torchvision from the PyTorch cu126 index (works on every Discovery GPU, V100 through H200), the rest pinned by `envs/constraints.txt` (the versions the test suite passes with). Mixing conda and pip builds of numpy/faiss/torch caused a NumPy 1.x/2.x ImportError in the first build.
- If no working conda is found, the setup job installs Miniforge to `$ROOT/miniforge3`. The existing `$ROOT/anaconda3` holds only `lib/` and is skipped.
- If the GPU partition or account differs, edit `GPU=` in `slurm/submit_pipeline.sh` or `export SBATCH_ACCOUNT=...`.
- To work interactively (debugging, the review app), use an interactive job, not the submit node: `srun --partition=gpuq --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=4:00:00 --pty bash`, then `source slurm/common.sh`.

## 1. Order of work (recommended)
| # | Command | Where | Purpose / decision it informs |
|---|---|---|---|
| 1 | `submit_pipeline.sh prep -o run.tag=pilot -o slides.limit=10` | CPU+GPU array | Manifest (dedupe and pseudonyms), QC, detection, crops, morphometrics, proxy labels |
| 2 | `submit_pipeline.sh deteval -o run.tag=pilot` | GPU | YOLO (squamous only) vs Cellpose vs ensemble against GT polygons. Set `detect.backend` from `detect_eval/summary.csv` |
| 3 | `submit_pipeline.sh bench -o run.tag=pilot` | GPU | Encoder × FOV × pooling. Read `bench/bench_ranking.csv`; set `embed.encoder`, `embed.fov_um` and `embed.pooling` |
| 4 | `cytocluster simulate -o run.tag=pilot` | CPU | Effort curve: cluster review vs random labelling. Sanity check before involving the pathologist |
| 5 | `submit_pipeline.sh prep -o run.tag=v1` | all slides | Full cohort (see §2b for sizing, `GPU_TASKS=64`, and reusing pilot slides) |
| 6 | `submit_pipeline.sh ssl -o run.tag=v1` | GPU, days | Embed with CytoFM, curate about 2M cells, continue DINO+iBOT. Exports `ssl/run/best_backbone.safetensors` |
| 7 | `submit_pipeline.sh bench -o run.tag=v1 -o encoders.benchmark=[cytofm] -o ...` | GPU | Compare the adapted CytoFM (`-o embed.checkpoint=.../best_backbone.safetensors`) with the stage-3 winner |
| 8 | `submit_pipeline.sh cluster -o run.tag=v1 -o embed.encoder=<best> [-o embed.checkpoint=...]` | mixed | Embed, batch correction, L1/L2 clusters, rare + atypia scores, CONCH names, review bundle |
| 8b | `submit_pipeline.sh post -o run.tag=v1 -o embed.encoder=<best>` | CPU+1 GPU | Same as 8 without re-embedding (re-cluster after changing `batch`/`cluster` settings). `recluster` also skips batch; `relabel` also skips rare (rare depends only on L1; set `RARE_JOB=<id>` to wait for a running rare job); `review` runs only name -> review-build; `atypia` runs only the atypia probe -> review-build. Add `-o run.variant=<v>` to keep a variant's cluster/rare/naming/atypia/review outputs (and `review.sqlite`) under `outputs/<tag>/variants/<v>/`; `-o embed.name=cytofm+uni2h_fov48` clusters the L2-normalised concatenation of two embedding folders |
| 8c | `cytocluster evaluate -o run.tag=v1 [-o run.variant=<v>]` | CPU (srun, 16 GB) | Proxy-label AMI/purity, abnormal-cell concentration, slide leakage and atypia enrichment -> `cluster/eval.json` + `eval_labels.csv`. `--cluster-dir outputs/<tag>/_v0/cluster` evaluates an older run the same way |
| 8d | `cytocluster al-sim -o run.tag=v1 [--oracle proxy,l1,l2] [--pool 30000] [--budgets 24,48,96,192,384]` | CPU (16 cores, 64 GB, ~1-2 h) | Simulates the *Label next* queue (random / cluster_margin / typiclust_margin / hybrid) against proxy or cluster labels with slide-grouped folds -> `review/al_sim/<oracle>{,_summary}.csv` (balanced accuracy, macro-F1, classes and rare classes found per label budget). The l1/l2 oracles come from the same embedding, so treat them as a coverage check only |
| 8e | `submit_pipeline.sh slides -o run.tag=v1 -o ...` (`cytocluster review-slides`) | CPU (8 cores, 96 GB, ~30-60 min full cohort) | Slide-by-slide tables + thumbnails in the bundle (`slides.parquet`, `slide_comp.parquet`, `slides/<uid>.{parquet,jpg}`). Runs automatically after every `review-build`. Several reviewers: each serves with `-o review.db=$HOME/cc_review_<initials>.sqlite`; `cytocluster review-merge <files>` combines them. See `docs/REVIEW_GUIDE.md` |
| 9 | `cytocluster review-serve -o run.tag=v1` | interactive node | Pathologist review (see below) |
| 10 | `cytocluster propagate -o run.tag=v1` | CPU (8 cores, 64G) | Labels for all cells from the review DB (linear classifier on reviewed cells + accepted clusters), plus cells to re-check. Also the review app's **Update labels for all cells** button |

Every step writes `outputs/<tag>/_manifests/<step>_*.json`, which records the git SHA, config hash, host and SLURM IDs. Per-slide steps skip finished slides, so a failed array can simply be resubmitted. SSL resumes from `checkpoint.pt`.

## 2. Resources (starting points)
| Step | Resources | Notes |
|---|---|---|
| detect | 1 GPU, 4 CPUs, 24 GB | About 1.7 h per slide with the ensemble on an L40S (~240 tiles/min, GPU ~60% busy). Use `--max-tiles 20` for smoke tests |
| embed | 1 GPU | ViT-B ≈ 2–4k crops/s; ViT-H (UNI2-h) measured on the pilot: ≈ 70/s on L40S, 32/s V100, 27/s 2080 Ti, 19/s A100 MIG slice |
| batch, cluster, rare | CPU, 192–256 GB | FAISS HNSW for more than 200k cells; clustering runs on a 1M-cell slide-balanced subsample (70% E / 30% S compartment) |
| ssl | 1–4 GPUs, 7 days | `sbatch --gres=gpu:4 slurm/ssl.sbatch -o run.tag=v1` uses DDP through torchrun |

GPU steps go to `gpuq,gpu_preempt` with `--requeue` and an 8 h limit (gpu_preempt's maximum). The
GPU array has up to `GPU_TASKS=32` tasks, with at most `GPU_MAX=8` running at once. Each task handles
about 6 slides on the full cohort, and slides that are already finished are skipped. `embed` also saves
every `embed.chunk_cells` (50k) cells under `embed/<name>/<uid>.part/`, and GPU jobs get `--signal=B:USR1@600`:
10 min before the limit `step.sbatch` requeues the job itself (at most `MAX_REQUEUE=3` times), so a slow card
or a preemption resumes from the last chunk instead of restarting the slide. `batch` refuses to run if any
selected slide has no embedding, so a dependency of `afterany` on an embed array is safe. Override with
`GPU_PARTITION=gpuq GPU_TIME=48:00:00`. The `free` account is capped at 32 CPUs for all of your running
jobs combined, so jobs show `AssocGrpCpuLimit` while they wait.

## 2b. Full cohort (189 slides, ~66M objects)
Costs measured on the 10-slide pilot (3.49M objects, ~350k per slide), scaled ×18.9:

| Stage | Pilot per slide | Full cohort | Wall time (GPU_MAX=8 / 32-CPU cap) |
|---|---|---|---|
| detect | 1.65 GPU-h (max 2.2) | ~310 GPU-h | ~40 h |
| crops + morph | 0.9 + 0.6 CPU-h | ~280 CPU-h | ~1–2 days (8 × 4-CPU tasks) |
| embed CytoFM (ViT-B) | 0.25 GPU-h | ~47 GPU-h | ~6 h |
| embed UNI2-h (ViT-H, `embed.batch_size=64` on 11 GB cards) | 2.8 GPU-h (measured: 28 GPU-h / 3.49M cells on mixed cards, 19–70 cells/s) | ~530 GPU-h | ~2.5–3 days |
| batch / cluster / rare / review-build | ~1.4 / 0.4 / 0.1 / 0.1 h (whole pilot, UNI2-h) | batch ~8–9 h (transform reads every embedding; `BATCH_TIME` default 24 h), others a few hours | — |

Storage: crops ~2.1 TB more (69% of crop bytes are small objects), CytoFM embeddings ~230 GB fp16
(UNI2-h `cls_mean` is 3072-d: ~6 KB/cell, ~400 GB), batch `Z.npy` ~34 GB. On DartFS the batch step's random
subsample read is slow (UNI2-h pilot: 45 min for 300k rows), so budget `batch` hours, not minutes, at full scale. The project filesystem was 95% full (13 TB free) at the pilot.

Memory at 66M cells: `embed` folders and `Z.npy` are never loaded whole. Curation, batch fitting and
atypia read only the rows they need, the batch transform and atypia scoring go one slide at a time, clustering
loads only its 1M-cell subsample and kNN-assigns the rest in chunks, and rare scores for large L1 clusters
(and the global score) use a random `rare.ref_max` reference sample. `rare` and `review-build` still hold one
normalised copy of `Z` (~34 GB), so give them `BIG_MEM=256G`.

```bash
cd $PROJECT && export PROJECT=$PWD
bash slurm/link_slides.sh pilot full          # reuse the 10 pilot slides (qc/detect/crops/morph/embed)
# Detect: 64 tasks => ~3 slides (~5-7 h) per task, inside gpu_preempt's 8 h limit
GPU_TASKS=64 bash slurm/submit_pipeline.sh prep -o run.tag=full
# after prep, with the encoder chosen from the pilot variant comparison:
# (AFTER=<morph job>:<labels job> queues it behind a still-running prep; 96 tasks => ~2 slides (~5-6 GPU-h) each)
GPU_TASKS=96 EMBED_CPUS=3 EMBED_MEM=32G BIG_MEM=256G BATCH_MEM=128G \
  bash slurm/submit_pipeline.sh cluster -o run.tag=full -o embed.encoder=uni2h \
    -o embed.fov_um=48 -o embed.name=uni2h_fov48 -o embed.batch_size=64 -o run.num_workers=3
```
The pilot comparison (`cytocluster evaluate`, 658 proxy-labelled cells) chose UNI2-h at 48 µm over CytoFM:
L2 AMI 0.32 vs 0.14, purity 0.84 vs 0.70, abnormal proxy cells in enriched clusters 68% vs 38%, max atypia
enrichment 25.6× vs 14.6×, lower slide leakage (0.55 vs 0.59 normalised top-slide fraction).
Concatenating CytoFM + UNI2-h (`embed.name=cytofm+uni2h_fov48`) was worse than UNI2-h alone (L2 AMI 0.22,
leakage 0.65) for the same atypia AUROC, so it is not used.

**Full-cohort result (UNI2-h, Oct 2026).** Measured wall time: detect ~1.5 days, crops ~1.5 days (one
1.45M-cell slide took 7 h), embed ~3 days, batch 4.8 h, cluster 1.2 h, rare 0.7 h, atypia 1.9 h.
70.1M objects -> 13 L1 / 122 L2 clusters; 140k rare candidates; atypia probe within-slide LOSO AUROC 0.864.
Slide leakage nearly vanished (L2 clusters from a single slide: 0.8% vs 59% in the pilot; normalised top-slide
fraction 0.09 vs 0.55). Proxy agreement looks lower (L2 AMI 0.15 on 1,663 labelled cells), but the proxy labels
are slide-confounded: slide identity alone gives AMI 0.315 with the label (15 slides, ~80% of a slide's labelled
cells share one label), which matches the pilot's 0.32. On the same 658 pilot cells the full clustering gives
L1 AMI 0.32 / L2 0.21, so the pilot's higher L2 AMI largely reflected slide identity. Treat proxy AMI as weak
evidence; the pathologist review is the real test. CONCH names again failed validation (AUROC 0.50) and are hidden.

## 3. Review app over an SSH tunnel
Reviewers (anyone with Discovery access to the share) follow [REVIEW_GUIDE.md](REVIEW_GUIDE.md). In short, on the submit node:
```bash
cd $ROOT/cytocluster && bash slurm/review.sh 4      # submits review-serve (4 CPUs, 48G, 4 h) and waits for the node
# it prints the tunnel to run on the laptop, e.g.
ssh -N -L 8765:localhost:<port> -J <netid>@discovery8.dartmouth.edu <netid>@<node>
open http://localhost:8765
```
The app binds to 127.0.0.1 on the compute node only, so the tunnel must end *on* that node (`-J`); each user gets
their own port, so several reviewers can share a node. Each reviewer writes `outputs/<tag>/review/reviewers/<netid>.sqlite`
(`REVIEW_DB=` overrides; `RUN_ARGS=` selects another run, default the full UNI2-h run). Merge them into the
project DB with `cytocluster review-merge outputs/<tag>/review/reviewers/*.sqlite <run overrides>` (in a job; safe to repeat).
The Slides tab needs `review-slides` (row 8e) and reads cell context straight from the WSIs, so nothing leaves the cluster.

## 4. Smoke test (1 slide, ~30 min on one GPU)
```bash
cd $ROOT/cytocluster && source slurm/common.sh      # light: only activates the env
sbatch --partition=gpuq --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=4:00:00 \
       --job-name=cc_smoke --output=logs/%x_%j.out --wrap "bash scripts/smoke.sh"
```
`scripts/smoke.sh` runs every stage on one slide with tag `smoke`. Check `logs/cc_smoke_<jobid>.out`; it ends with a `cytocluster info` listing.

## 5. Troubleshooting
- **`GatedRepoError 401` / "sending unauthenticated requests".** The token file is missing or malformed (it must hold the bare `hf_...` token only), or you have not accepted the model licence on huggingface.co. Jobs print a warning when the file is malformed.
- **System tools (`curl`, `git`) fail with library errors on Discovery.** `~/.bashrc` line 9 prepends `$ROOT/anaconda3/lib` (a leftover with only `lib/`) to `LD_LIBRARY_PATH`. Our jobs strip it in `slurm/common.sh`; delete that line from `~/.bashrc` to fix your login shell too.
- **Segfault in kNN/k-means.** torch and faiss can load clashing OpenMP runtimes. `export CYTOCLUSTER_FAISS=0` falls back to scikit-learn, which is slower but identical in function. faiss is disabled by default on macOS; enable it with `CYTOCLUSTER_FAISS=1`.
- **Cells split at tile borders.** `detect.overlap_px` (default 256 px = 64 µm at 0.25 mpp) must be at least the largest single-cell diameter. Detections cut by an interior tile edge are flagged `truncated` and lose to whole-cell detections in NMS.
- **Isolated cells missed.** Tile selection is recall-first (`detect.min_tile_fg: 0.0` keeps any tile with stained pixels). Raise it only if detection time is a problem.
- **`OpenSlideError: Not a JPEG file`** — a few Aperio files contain a corrupt JPEG tile at one pyramid level. Reads now reopen the
  handle, re-read the region from a finer level (or return white if too large), and count it as `read_errors` in the slide's QC json.
- **detect-eval scores** — cx_20260513 GT has 3 polygons per cell (`squamous` whole cell, `C` cytoplasm, `N` nucleus); detect-eval
  scores against `squamous` by default (`--include-regex` to change).
- **`OSError: AF_UNIX path too long` / a GPU job that hangs after DataLoader worker tracebacks.** Worker processes pass tensors over
  Unix sockets created under `$TMPDIR`, and the socket path must be under 108 characters. Jobs therefore use `~/.cct/<jobid>` (set
  `CC_TMP_BASE` to change it), not the long project path. A harmless `Device or resource busy: '.nfs…'` traceback can appear at exit
  on NFS; the job's exit trap removes the folder.
