# CytoCluster

Self-supervised phenotype discovery for cervical cytology whole-slide images. Pathologists label **clusters**, not cells.

```
slides ─► QC ─► detect/segment ─► cell crops (96 µm, tar shards) ─► morphometrics
                                        │
        encoder benchmark (CytoFM, UNI2-h, Virchow2, CONCH, …) ─► winner ─► continued SSL (DINO+iBOT on CytoFM)
                                        │
          embeddings ─► batch correction (auto) ─► L1/L2 clustering (stability-selected) ─► rare-cell + atypia scores
                                        │                                                       │
                     CONCH zero-shot suggestions ─► review bundle ─► review app (exemplars, Wilson purity check)
                                                                          │
                                         accepted labels ─► all-cell classifier + label-error flags
```

## Why this design
- **Fixed physical field of view.** Every crop is cell-centred at 96 µm (0.2857 µm/px). Cells are never rescaled to their bounding box, so size stays visible to the encoder. The encoder field of view (48/64/96 µm) is a centre crop taken at load time.
- **Benchmark before committing.** Several frozen encoders × FOV × pooling are scored on in-domain pathologist labels and on public sets (SIPaKMeD, Herlev, RIVA). Each is scored by kNN, linear probe, clustering NMI and slide leakage. Continued SSL is applied only to the commercially-usable CytoFM. UNI2-h, Virchow2 and CONCH are CC-BY-NC-ND, so they are used for inference only.
- **Compartments.** Most detections are small objects (RBCs, leukocytes, bare nuclei; `detect.is_small`). They are clustered separately (`S..` ids) from cell-sized objects (`E..` ids, mostly epithelial) so they cannot absorb epithelial phenotypes (`cluster.compartments`, `cluster.small_frac`).
- **Hierarchy plus stability.** L1 (cell families) and L2 (phenotypes) are fit on a slide-balanced subsample (equal share per slide, so cell-dense or bloody slides cannot dominate). The L2 resolution is the finest one whose bootstrap ARI is at least 0.75. When no resolution reaches that (common for morphological continua), the coarsest near-best resolution with ARI at least 0.5 is kept and flagged `stable=False` as a review split. Every cell is then assigned with a kNN-vote confidence.
- **Statistically honest review.** Labels are proposed from typical, boundary and outlier exemplars. A cluster is accepted only if a uniform random batch passes a Wilson 95% lower bound of 0.80 (29/30 cells agree).
- **Nothing is ever shown as ground truth without a pathologist.** CONCH names and proxy labels are only *suggestions*. CONCH names are first checked against the proxy-labelled cells (`naming/validation.json`). If they do not separate abnormal from benign cells (`naming.min_auroc`), the review app leaves them out. On the pilot they scored at or below chance (AUROC 0.39–0.48), so they are omitted there.
- **Validated without an annotator.** `simulate` replays the review with labelled cells acting as the oracle. It compares cluster review against random cell labelling at equal effort.

## Quick start (Discovery HPC)
```bash
cd /dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster
# once: HF token in ~/.cache/huggingface/token, then build the env as a batch job (see docs/HPC.md §0)
mkdir -p logs && sbatch slurm/setup_env.sbatch
export TAG=pilot
bash slurm/submit_pipeline.sh prep  -o run.tag=$TAG -o slides.limit=10   # small pilot first
bash slurm/submit_pipeline.sh deteval -o run.tag=$TAG                     # YOLO vs Cellpose vs ensemble
bash slurm/submit_pipeline.sh bench -o run.tag=$TAG                       # pick the encoder
bash slurm/submit_pipeline.sh cluster -o run.tag=$TAG -o embed.encoder=<winner>
```
Each step can also run directly, e.g. `cytocluster detect -o run.tag=dev -o slides.limit=1 --max-tiles 20`. Cohort facts (prep, scanners, known-positive slides, label crosswalk) are in `docs/data_facts.md`. See `docs/HPC.md` for the full order, resources, SSL and review-app tunnelling.

## Review app
```bash
cytocluster review-serve -o run.tag=$TAG            # on the cluster node; binds 127.0.0.1:8765 only
ssh -N -L 8765:localhost:8765 -J <netid>@discovery8.dartmouth.edu <netid>@<node>   # laptop; then open http://localhost:8765
```
For each cluster, propose a label from the exemplars. Then load a random batch and click the cells that do **not** fit. The app tells you whether to accept, sample more, or split. A *Candidates* tab lists cells for individual labelling: unsupervised outliers plus, from every slide, the top cells of a weakly supervised atypia probe. The probe is a linear model on the frozen embeddings, trained on the annotated geojson cells and optionally on public sets. It is chosen by leave-one-slide-out, within-slide AUROC; see `outputs/<tag>/atypia/loso.csv`. The list is cleaned before review (`review.candidates`): dark, vignetted crops are dropped, a cell within one crop field of view (48 µm) of a better-ranked candidate on the same slide is dropped, and outliers are spread round-robin over k-means groups of the embedding, so a recurring artifact such as air bubbles fills a few slots rather than hundreds. Marking a candidate *Artifact* hides the other candidates whose embedding is within cosine similarity `active.artifact_hide_sim` (0.55, calibrated on the full run) of it; once 10 artifacts are labelled, a probe also hides candidates with P(artifact) ≥ `active.artifact_hide_p`. Tick *show hidden look-alikes* to see them.

The *Label next* tab is an active-learning queue over a pool of `active.pool_size` cells sampled evenly across L2 clusters (`al_pool.*` in the bundle). Pool features are the embedding plus robust-z cell morphology (area, N:C ratio, shape, stain). Until `active.cold_start` labels exist, it shows *typical* cells (TypiClust: dense, cluster-representative cells, so early labels are not spent on outliers). After that it trains a linear probe and splits each batch of 24 between *unsure: A vs B* (Cluster-Margin: small margin, spread across clusters), *maybe C* (likely members of the rarest labelled classes) and *unexplored* (k-center over cells far from every label). The sparsest 10% are never queued. The queue skips non-diagnostic material: cells in clusters triaged as *Debris/artifact* (or labelled with an `active.skip_labels` class such as `rbc`), unless a junk L1's L2 child was accepted as a real class, plus look-alikes of cells labelled with a skip class. On real data the untriaged cold start is dominated by RBCs, cracks, blur and background, so triage clusters first (Clusters tab, Broad/Fine); the left panel shows how many cells are skipped. Each card shows why it was picked and the model's guess (hover for area, N:C ratio and L2 cluster). *Unsure* and *Skip* are recorded but not used for training. `cytocluster al-sim --oracle proxy,l1,l2` replays the strategy against known labels with slide-grouped folds and writes learning curves to `outputs/<tag>/review/al_sim/`. Every action is written to an audit table in `review.sqlite`.

The *Slides* tab reviews one slide at a time. It needs `cytocluster review-slides`, which writes per-slide tables and thumbnails into the bundle; the pipeline runs it after every `review-build`. For each slide it shows the thumbnail with cluster or candidate positions as dots, and its L2 composition with enrichment over the cohort (click a row for that cluster's cells on this slide). It also shows the slide's candidates and a *Label next* batch restricted to the slide, then records a slide impression (NILM … HSIL, unsatisfactory). **Double-click any cell** in any tab to open it in its slide: 150 µm and 600 µm views read live from the WSI, plus its position on the thumbnail. Review therefore runs on the cluster only, and no images leave it. Each reviewer runs their own `review-serve` with a personal `-o review.db=...`; `cytocluster review-merge <their .sqlite files>` combines them into the project DB. Step-by-step instructions for reviewers: [docs/REVIEW_GUIDE.md](docs/REVIEW_GUIDE.md).

## Layout
| Path | Contents |
|---|---|
| `configs/default.yaml` | every parameter; override with `-o key=value` |
| `configs/taxonomy.yaml` | Bethesda-oriented classes, CONCH prompts, label mappings for each source |
| `src/cytocluster/` | `io` `qc` `detect` `store` `morph` `encoders` `embed` `eval` `ssl` `batch` `cluster` `rare` `naming` `review` `propagate` |
| `slurm/` | `step.sbatch` (generic), `ssl.sbatch` (torchrun), `submit_pipeline.sh` (dependency chains) |
| `outputs/<tag>/` | all results (not in git) |
| `secure/` | slide-name ↔ pseudonym key (mode 600, never copied off DartFS) |

## Privacy
- Slides and crops stay on DartFS.
- Outputs use pseudonymous `slide_uid`s; the key lives in `secure/`.
- The review app listens on localhost only.
- `.gitignore` and the pre-commit hook block images, parquet, arrays and weights from git.
- Gated foundation models run locally; no data is sent to external APIs.

## Tests
`pip install -e .[all,dev] && pytest` runs on synthetic data: unit tests plus an end-to-end CLI → review-app → propagation run. It uses the real CytoFM checkpoint when one is found (`CYTOFM_WEIGHTS=...`). Use `pytest -m 'not slow'` to skip the end-to-end test. Troubleshooting: see `docs/HPC.md` §5.
