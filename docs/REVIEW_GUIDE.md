# Review guide

The review app runs as a SLURM job on Discovery and you view it through an SSH tunnel; no data leaves the
cluster. You need read and write access to the `VaickusL-nb` share. Slide IDs in the app are pseudonyms. Don't
export screenshots or cell IDs; use the in-app notes instead.

## Start
```bash
# on discovery8
cd /dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster
bash slurm/review.sh 4        # hours (≤ 24); 4 CPU / 48 GB, no GPU; ready in ~2 min
```
- **Tunnel:** the script prints a line of the form
  `ssh -N -L 8765:localhost:<port> -J <netid>@discovery8.dartmouth.edu <netid>@<node>`. Run that exact line on your
  own machine, then open http://localhost:8765.
- **Initials:** enter them at the top left; every action is recorded with them.
- **Saving:** decisions are saved continuously to `outputs/full/review/reviewers/<netid>.sqlite`, and re-running
  `review.sh` resumes where you stopped.
- **Stopping:** close the tunnel and `scancel <job>`.

## Workflow
**Suggested first session:** triage obvious debris and blood clusters in Clusters → Broad/Fine, then go slide by slide.

**Slides tab** (default; sorted by most atypical first)
- **Thumbnail:** candidate cells as dots; click a cluster row to show that cluster on the slide.
- **Composition table:** one row per L2 cluster with its share of the slide and **×** enrichment over the cohort
  (red ≥ 2×). Click a row for 48 of that cluster's cells on this slide.
- **Candidates:** the slide's top rare-cell and atypia-scored cells (atypia score: HSIL vs NILM AUROC 0.99 on 684 curated crops).
- **Label next from this slide:** active-learning batches restricted to the slide.
- **Labelling:** select cells, pick a class in the sticky bar, then **Label selected cells** (or **Artifact**).
- **Slide impression:** NILM … SCC / AGC / Unsatisfactory / Unsure, then **Mark reviewed → next slide**.

**Clusters tab** (labels the cluster across the whole cohort)
- **Levels:** Broad (13 L1) and Fine (122 L2).
- **Cluster page:**
  - exemplars: typical, boundary (nearest other clusters) and outliers;
  - top distinguishing features;
  - flags: *1 slide* (dominated by one slide), *unstable* (bootstrap-unstable split).
- **Actions:** **Propose label**, **Mixed → split** (label the L2 children instead), **Debris/artifact**, **Skip**.
- **Purity check:** after proposing, click **Load random batch** (30 random cells), mark the cells that do *not*
  fit, then **Submit**.
  - **Accepted** when the Wilson 95% lower bound is ≥ 0.80 (about 29 of 30 agree);
  - **likely mixed** when the upper bound is < 0.60;
  - otherwise it asks for another batch.
- **Inheritance:** an accepted L1 label covers its L2 children unless a child is labelled differently.
- **Merges:** **⇄** next to a nearest cluster suggests merging the two.

**Candidates tab**
- Cohort-wide rare and high-atypia cells.
- **Artifact** also hides look-alikes of that cell (embedding cosine ≥ 0.55).

**Label next tab** (active learning)
- The first 40 labels are typical cells; after that, uncertain, likely-rare and unexplored cells.
- The left panel shows cross-validated accuracy.
- Cells in debris-triaged clusters, and cells that resemble them, are never queued.

**Map tab** (UMAP of ~350k cells: every exemplar/candidate plus a random sample, ≥ 300 per fine cluster)
- **Colour by** broad/fine cluster, label, atypia or rare score, cell size, slide, or scan metadata
  (scanner, scan profile/stain, scanner + profile batch, scan date). Scan-metadata colours show whether
  cells group by scan rather than by morphology.
- **Hover** a dot for the cell, its mask, a 150 µm context view with the cell's outline drawn in cyan, and
  cluster and scan info; **click** pins the card (Esc unpins).
- **Legend:** click to highlight, double-click to zoom; scroll/drag to zoom and pan the map.
- **2D | 3D** (top right): the same cells in a separate 3-D UMAP. Drag to rotate, right- or shift-drag to pan,
  scroll to zoom; **Spin** turns it slowly. Hover, colours, legend and the cell card work as in 2D. Both are
  projections for browsing: distances are only roughly meaningful and the clusters come from the full embedding.
- **Show on map** on cluster and slide pages highlights those cells.

**Held-out tab** (blind evaluation)
- 300 random cells, one at a time, with a zoomable slide view; no cluster or model hints.
- **←/→** move, **Enter** saves and advances. Each reviewer labels independently.
- These labels are never trained on; they measure how accurate the propagated labels are.

**Everywhere**
- **Cells: Crop | Cell only | Cell, zoomed** (top bar): show the full crop, or only the segmented cell
  (detection mask; neighbours greyed out), optionally enlarged to fill the tile.
- Double-click any cell to open the slide around it: scroll to zoom, drag to pan, outlines of this cell or of
  all detected cells (with their clusters on hover); click another outlined cell to switch to it.
- New classes: **＋ New class…** at the bottom of any class menu.
- Prefer **Unsure**/**Skip** to guessing.

## Labels for all cells
**Update labels for all cells**, at the bottom left, submits a ~8 min job:
- It trains a linear classifier on your labelled cells and accepted clusters, then labels all 70M cells.
- Cells outside labelled clusters are labelled only at p ≥ 0.6.
- You can keep reviewing while it runs.

Once it has run, these appear:
- **Labels for all cells on this slide:** the slide's label composition.
- **Cells to check:** cells the classifier strongly contradicts. Many from one cluster suggests **Mixed → split**.
- **Model predicts:** on each cluster page.

It needs at least two classes, and becomes useful after several accepted clusters and a few hundred cells.

## Troubleshooting
| Problem | Fix |
|---|---|
| `review.sh`: *job ended* | See `~/cc_review_logs/review_<job>.out` |
| Tunnel *Permission denied* | The job ended (`squeue --me`); rerun `review.sh` |
| *Address already in use* | Change the local port, e.g. `-L 8790:localhost:<port>`, and open :8790 |
| First *Label next* batch slow (~30 s) | Pool loads once per session |
| Other reviewers' labels not visible | By design; reviewer DBs are merged afterwards (see `HPC.md`) |
