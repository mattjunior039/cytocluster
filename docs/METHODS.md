# Methods

What each step does. Settings are in [configs/default.yaml](../configs/default.yaml).

| Step | Method | Settings |
|---|---|---|
| QC | Tissue mask on a thumbnail, then blur and foreground filters on 256 µm tiles | `qc` |
| Detect | A YOLO segmentation model and Cellpose-SAM together, with overlapping detections merged | `detect` |
| Crops | 96 µm square around each cell, never rescaled to the cell's size | `crops` |
| Morph | Area, nucleus-to-cytoplasm ratio, shape, stain and focus features | `morph` |
| Embed | Frozen encoder (UNI2-h, CytoFM, Virchow2, CONCH, Phikon-v2, DINOv2 or ResNet-50) | `embed` |
| Batch | PCA, then a correction chosen automatically: none, centring or Harmony | `batch` |
| Cluster | Slide-balanced subsample, kNN graph and Leiden for L1, then Leiden inside each L1 for L2. All other cells are assigned by kNN vote | `cluster` |
| Rare | kNN distance, local outlier factor, isolation forest and shape outliers within each L1 | `rare` |
| Atypia | Linear probe on the embeddings behind a cell-or-background gate, checked leave-one-slide-out | `atypia` |
| Naming | CONCH zero-shot names, shown only if they pass a check against labelled cells | `naming` |
| Review | Typical, boundary and outlier examples per cluster, purity checks, and an active-learning queue | `review`, `active` |
| Map | 2-D and 3-D UMAP for browsing. Clustering does not use it | `review.map` |
| Propagate | Logistic regression trained on reviewed cells and accepted clusters | `propagate` |

## Design choices

- Fixed field of view. Cell size helps diagnosis, so crops keep their physical scale.
- Correct for scanner and scan profile, not for slide. Correcting by slide would remove real differences between slides.
- Small objects are clustered separately, so blood cells and debris don't absorb epithelial cell types.
- The subsample is balanced across slides, so a dense or bloody slide can't define the clusters.
- L2 uses the finest resolution that stays stable when the cells are resampled. Clusters that don't reach that are flagged.
- A cluster label is accepted when the lower 95% bound on its purity, from a random sample of its cells, is at least 0.80.
- A set of random cells is labelled blind and kept out of training, to measure how accurate the spread labels are.
