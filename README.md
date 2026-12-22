# CytoCluster

A pipeline for finding and labelling cell types in whole-slide images of Pap smears.

It detects every cell on a slide, turns each one into an embedding with a frozen pathology foundation model, and groups the cells into a two-level hierarchy of clusters. A pathologist labels clusters and slides in a review app instead of clicking through single cells, and those labels then spread to every cell.

This repository holds code only. It has no slides, images, labels, model weights or results.

```
slides -> QC -> detect (YOLO + Cellpose) -> fixed-size crops -> shape and stain features
       -> embeddings -> batch correction (Harmony) -> Leiden clusters (L1, L2)
       -> rare-cell and atypia scores -> review app -> labels for every cell
```

## Try it without any data

The tests build synthetic slides and run the whole pipeline on them, review app included.

```bash
pip install -e .[all,dev]
pytest                  # add -m 'not slow' to skip the end-to-end run
```

## Run it on your own slides

1. Put `.svs` slides in `data/slides`, next to this folder, or change `paths` in [configs/default.yaml](configs/default.yaml).
2. Set `CYTOCLUSTER_ROOT` if your data live somewhere else.
3. Run the steps with `cytocluster <step>`, or submit them all to a SLURM cluster as described in [docs/CLUSTER.md](docs/CLUSTER.md).
4. Open the review app and start labelling. [docs/REVIEW_GUIDE.md](docs/REVIEW_GUIDE.md) explains each tab.

UNI2-h, Virchow2 and CONCH are gated on Hugging Face. You have to accept their licences yourself, and this code never redistributes their weights.

## Layout

| Path | Contents |
|---|---|
| `src/cytocluster/` | One folder per step, plus the command line in `cli.py` |
| `configs/default.yaml` | Every parameter. Override any of them with `-o key=value` |
| `configs/taxonomy.yaml` | Cell classes, and how other label sets map onto them |
| `slurm/` | Job scripts for a SLURM cluster |
| `docs/METHODS.md` | What each step does and why |
| `tests/` | Unit tests and the end-to-end test, all on synthetic data |

## Privacy

- Slides get random IDs. The file that links an ID to a slide name is written to `secure/`, which git ignores.
- The review app only listens on localhost.
- `.gitignore` and a pre-commit hook block images, tables, arrays and weights from being committed.

## Licence

No open-source licence has been chosen, so please ask before reusing the code.
