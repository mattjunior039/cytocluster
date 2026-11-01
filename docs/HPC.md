# Running on Discovery

```bash
export ROOT=/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill
export SBATCH_ACCOUNT=free SLURM_ACCOUNT=free     # or your own account
cd $ROOT/cytocluster
```
`cytocluster` finds the root automatically, also via the `/Volumes/...` mount on a Mac; set `CYTOCLUSTER_ROOT`
to override it. Do all compute in `sbatch`/`srun` jobs. Jobs `source slurm/common.sh`, which activates the env and
keeps caches and temp files inside the project folder (`.cache/`).

## Setup (once per user)
```bash
mkdir -p ~/.cache/huggingface && chmod 700 ~/.cache/huggingface
# bare hf_... token only; the account must have accepted the UNI2-h / Virchow2 / CONCH licences
read -rs T && printf '%s' "$T" > ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token; unset T
```
The shared conda environment (`$ROOT/envs/cytocluster`) and the model weights (`models/`) already exist. To
rebuild them, run `sbatch [--export=ALL,REBUILD=1] slurm/setup_env.sbatch`. That gives Python 3.11, with torch
cu126 and the other packages from pip, pinned by `envs/constraints.txt`. For interactive work, use an `srun --pty`
job and `source slurm/common.sh`.

## Pipeline
`slurm/submit_pipeline.sh <phase> [-o key=value ...]` submits dependency chains. Per-slide steps skip finished
slides, so you can resubmit after failures. Each step writes `outputs/<tag>/_manifests/` with the git SHA, config
hash and job IDs.

| Phase | Steps |
|---|---|
| `prep` | manifest → qc → detect (GPU array) → crops → morph, plus proxy labels |
| `deteval` | Detector comparison against GT polygons |
| `bench` | Encoder × FOV × pooling benchmark → `bench/bench_ranking.csv` |
| `cluster` | embed (GPU array) → batch → cluster → rare + name + atypia → review-build → review-slides |
| `post` / `recluster` / `relabel` / `review` / `atypia` / `slides` | Partial re-runs without re-embedding; see the script header |
| `ssl` | DINO+iBOT continued pretraining, CytoFM init (not run yet; days on 1–4 GPUs). UNI2-h port planned (METHODS, Future work 6) |

Extra CLI commands: `evaluate` (proxy metrics → `cluster/eval.json`), `al-sim` (active-learning simulation),
`propagate`, `review-merge`, `info`. `-o run.variant=<v>` writes cluster/review outputs to
`outputs/<tag>/variants/<v>/`.

**Production run** (reproduces `outputs/full`; `RUN` is reused below):
```bash
RUN="-o run.tag=full -o embed.encoder=uni2h -o embed.fov_um=48 -o embed.name=uni2h_fov48"
GPU_TASKS=64 bash slurm/submit_pipeline.sh prep -o run.tag=full
GPU_TASKS=96 EMBED_CPUS=3 EMBED_MEM=32G BIG_MEM=256G BATCH_MEM=128G \
  bash slurm/submit_pipeline.sh cluster $RUN -o embed.batch_size=64 -o run.num_workers=3
```
The config defaults (`embed.encoder: cytofm`, `fov_um: 64`) are the benchmark baseline. Always pass the `RUN`
overrides for the production run.

## Resources (full cohort, measured)
| Step | Resources | Wall time |
|---|---|---|
| detect | 1 GPU, 4 CPU, 24 GB per task; ~1.7 GPU-h/slide | ~1.5 d |
| crops + morph | 4 CPU per task | ~1.5 d |
| embed (UNI2-h) | 1 GPU; 19–70 cells/s depending on card; ~530 GPU-h | ~3 d |
| batch / cluster / rare / atypia | CPU, 128–256 GB | 4.8 h / 1.2 h / 0.7 h / 1.9 h |
| review-slides / propagate | 8 CPU, 32 / 64 GB | ~6 / ~8 min |

GPU jobs use `gpuq,gpu_preempt`, have an 8 h limit, and self-requeue on `USR1` (embedding resumes from 50k-cell
chunks). The `free` account is capped at 32 CPUs in total (`AssocGrpCpuLimit`). Storage: `outputs/full` is about
2.9 TB, mostly crops and embeddings, and 10 of its slides are symlinks into `outputs/pilot`.

## Review administration
- **Serve:** `bash slurm/review.sh [hours]` (see `REVIEW_GUIDE.md`).
  - Each reviewer gets a per-user port and writes `outputs/full/review/reviewers/<netid>.sqlite`.
  - `RUN_ARGS=` selects another run; `REVIEW_DB=` sets another DB file.
- **Merge** into `outputs/full/review/review.sqlite` (safe to repeat):
  ```bash
  srun -c2 --mem=8G -t 30 bash -c "source slurm/common.sh; cytocluster review-merge outputs/full/review/reviewers/*.sqlite $RUN"
  ```
- **Propagate** from the merged DB:
  - Run `sbatch -c8 --mem=64G -t 2:00:00 slurm/step.sbatch propagate $RUN`.
  - It writes `outputs/full/propagate/labels.parquet`: one row per cell with label, confidence, source and
    suspect flags.
  - The in-app button writes per-reviewer results to `propagate/<db name>/` instead.
- **Held-out evaluation** (after propagate):
  `srun -c4 --mem=32G -t 30 bash -c "source slurm/common.sh; cytocluster heldout-eval $RUN"`. Writes
  `heldout_eval.json` (per-reviewer coverage, accuracy, balanced accuracy; pairwise κ) and per-class / per-cell
  CSVs to the propagate dir. Merge copies held-out labels too.
- **Audit:** every action is logged with a timestamp in the `audit` table of each reviewer DB.

## Tests and smoke run
- **Unit tests:** run `pytest` (add `-m 'not slow'` to skip the end-to-end test).
- **One-slide smoke run:**
  ```bash
  sbatch --partition=gpuq --gres=gpu:1 -c8 --mem=48G -t 4:00:00 -o logs/%x_%j.out --wrap "bash scripts/smoke.sh"
  ```
  It runs every stage under tag `smoke`.

## Troubleshooting
- **HF `401` / `GatedRepoError`:** the token file is not a bare token, or a model licence has not been accepted.
- **`curl` or `git` library errors:** a stale `$ROOT/anaconda3/lib` in `LD_LIBRARY_PATH` in `~/.bashrc`. Jobs
  strip it in `common.sh`.
- **Segfault in kNN or k-means:** an OpenMP clash between torch and faiss. Set `CYTOCLUSTER_FAISS=0` to fall back
  to sklearn.
- **`AF_UNIX path too long`, or hung DataLoader workers:** jobs use `~/.cct/<jobid>` as `TMPDIR`; set
  `CC_TMP_BASE` to change it.
- **`OpenSlideError: Not a JPEG file`:** a corrupt Aperio tile. It is re-read from another level and counted in
  the QC json as `read_errors`.
