# Running on a SLURM cluster

```bash
export ROOT=/path/to/project          # holds this repository, data/ and envs/
export SBATCH_ACCOUNT=<your account>  # if your cluster needs one
export GPU_PARTITION=<gpu partition>  # default: gpu
cd $ROOT/cytocluster
```

Every job sources `slurm/common.sh`, which activates the conda environment and keeps caches inside the project folder.

## Setup

```bash
mkdir -p ~/.cache/huggingface && chmod 700 ~/.cache/huggingface
# the token only; the account must have accepted the UNI2-h, Virchow2 and CONCH licences
read -rs T && printf '%s' "$T" > ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token; unset T
sbatch slurm/setup_env.sbatch         # builds $ROOT/envs/cytocluster; add --export=ALL,REBUILD=1 to rebuild it
```

## Pipeline

`slurm/submit_pipeline.sh <phase> [-o key=value ...]` submits a chain of dependent jobs. Finished slides are skipped, so you can resubmit after a failure.

| Phase | Steps |
|---|---|
| `prep` | manifest, qc, detect (GPU array), crops, morph, labels |
| `deteval` | Compares detectors against your own polygons |
| `bench` | Compares encoders, fields of view and pooling |
| `cluster` | embed (GPU array), batch, cluster, rare, name, atypia, then builds the review data |
| `post`, `recluster`, `relabel`, `review`, `atypia`, `slides` | Partial re-runs that reuse the embeddings. See the top of the script |
| `ssl` | Continued self-supervised training of CytoFM |

A run with UNI2-h:

```bash
RUN="-o run.tag=full -o embed.encoder=uni2h -o embed.fov_um=48 -o embed.name=uni2h_fov48"
bash slurm/submit_pipeline.sh prep -o run.tag=full
bash slurm/submit_pipeline.sh cluster $RUN
```

For hundreds of slides, set `BIG_MEM=256G BATCH_MEM=128G` and raise `GPU_TASKS`.

## Review

- Serve: `LOGIN_HOST=<login node> bash slurm/review.sh [hours]`. Each reviewer gets their own port and decisions file.
- Merge: `cytocluster review-merge outputs/full/review/reviewers/*.sqlite $RUN`
- Label every cell: `sbatch -c8 --mem=64G -t 2:00:00 slurm/step.sbatch propagate $RUN`
- Score against the blind set: `cytocluster heldout-eval $RUN`

## Smoke test

`scripts/smoke.sh` runs every stage on one slide. Submit it to a GPU node with `sbatch --wrap "bash scripts/smoke.sh"`.

## Troubleshooting

- `401` or `GatedRepoError` from Hugging Face: the token file holds more than the token, or a licence hasn't been accepted.
- Segfault in kNN or k-means: torch and faiss are clashing over OpenMP. Set `CYTOCLUSTER_FAISS=0` to use scikit-learn.
- `AF_UNIX path too long`, or data loaders that hang: jobs use `~/.cct/<jobid>` for temporary files. Change it with `CC_TMP_BASE`.
- `OpenSlideError: Not a JPEG file`: a corrupt tile. It is re-read from another level and counted in the QC file as `read_errors`.
