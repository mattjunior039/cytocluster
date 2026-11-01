# CytoCluster

Unsupervised phenotyping of cervical-cytology cells from whole-slide images. Cells are embedded with a frozen
pathology foundation model (UNI2-h) and grouped into a two-level hierarchy of clusters. A pathologist then labels
**clusters and slides** rather than individual cells, and the labels are propagated to every cell.

Current run (`outputs/full`): 189 conventional Pap smears, 70.1M detected objects, 13 L1 / 122 L2 clusters.

```
slides → QC → detect (YOLO+Cellpose) → 96 µm crops → morphometrics
       → UNI2-h embeddings (48 µm) → Harmony (scan batch) → Leiden L1/L2 → rare + atypia scores
       → review app (cluster / slide / active-learning labelling) → label propagation to all cells
```

## Docs
| | |
|---|---|
| [docs/METHODS.md](docs/METHODS.md) | Method, results, decisions, limitations, future work |
| [docs/HPC.md](docs/HPC.md) | Running and re-running the pipeline on Discovery |
| [docs/REVIEW_GUIDE.md](docs/REVIEW_GUIDE.md) | Using the review app |
| [docs/CYTOPATHOLOGIST.md](docs/CYTOPATHOLOGIST.md) | How a cytopathologist can help, and open questions |

## Layout
| Path | Contents |
|---|---|
| `configs/default.yaml` | All parameters; override with `-o key=value` |
| `configs/taxonomy.yaml` | Label classes and mappings for each label source |
| `src/cytocluster/` | `io` `qc` `detect` `store` `morph` `encoders` `embed` `eval` `ssl` `batch` `cluster` `rare` `naming` `review` `propagate`; CLI in `cli.py` |
| `slurm/` | `submit_pipeline.sh` (dependency chains), `step.sbatch`, `review.sh`, `ssl.sbatch` |
| `outputs/<tag>/` | All results (cluster only, not in git). The `full` run symlinks 10 slides' per-slide outputs from `pilot`, so keep `pilot` |
| `secure/` | Slide-name ↔ pseudonym key (never leaves DartFS) |

## Privacy
- Slides, crops and outputs stay on DartFS; outputs use pseudonymous `slide_uid`s.
- The review app binds to localhost on a compute node and is reached by SSH tunnel.
- `.gitignore` and the pre-commit hook keep images, tables, arrays and weights out of git.
- Gated models (UNI2-h, Virchow2, CONCH; CC-BY-NC-ND) run locally. Permission to modify UNI2-h has been
  obtained; adapted weights stay on DartFS and are not redistributed.

## Tests
`pip install -e .[all,dev] && pytest` runs on synthetic data, including an end-to-end CLI → review app →
propagation run. Use `pytest -m 'not slow'` to skip the end-to-end test.
