# Methods, results and future work

## Data
- **Slides:** 189 conventional Pap smears from Honduras screening, scanned at Dartmouth on 2 Aperio AT2 units
  (138/51) at 40×. There are 3 scan profiles; scanner × profile gives 5 `scan_batch` values.
- **Slide diagnoses:** none available; every slide is `unknown`. `paths.slide_status` accepts a
  `slide_name,status` CSV if confirmed diagnoses are obtained (adds `positive_enrichment` to cluster cards).
- **Existing labels**, used only for the encoder benchmark, the atypia probe and its validation:
  - 3-tier QuPath polygons (`Pipeline_New/data/external_links/geojson_annots`): 15 slides, 2,007 cells,
    benign / atypical / dysplasia. From Esther Jin's 2025 intern project (`geojson_annots_positive_three_tiered`);
    annotator and criteria unrecorded. **Unverified.** Trains the atypia probe; weighted 2× in the benchmark.
  - "Honduras" crops (`Pipeline_New/clean_data_pngs`): 10 slides, 684 cells (NILM 378 / LSIL 66 / HSIL 240).
    YOLO detections (1024 px tile + confidence in the filename) sorted by class; from I-Chuang Liao's
    (cytopathologist) curated datasets (`cx_20260513/PIPELINE.md`). **Trusted.** Held out: used only to validate
    the atypia probe (`scripts/validate_atypia_honduras.py`).

  Both sets are slide-confounded. 9 of the 10 Honduras slides are 3-tier slides, but only 20 of 684 crop tiles
  contain a 3-tier polygon (random-tile baseline 27/669), so the cells are largely independent. Template-matching
  those crops into the WSI gives a cell-level match for 17 cells: HSIL → dysplasia 11/12 (1 atypical);
  NILM → benign 2, atypical 2 (the 1 LSIL match is unreliable). Clustering, rare-cell scoring, review and
  propagation use neither.
- **Positive slides (inferred):** I-Chuang Liao's notes list 16 positive WSIs (`cx_20260513/HANDOFF.md`); the 15
  3-tier slides + 469506 give exactly 16, and her QuPath projects open 5 of them from `positive WSI/`. Not
  confirmed; the grade is unknown.
- **Working crosswalk:** benign → NILM, dysplasia → HSIL, atypical → borderline (ASC-like; includes some cells
  I-Chuang Liao called NILM). `configs/taxonomy.yaml` puts atypical in the ASC-US/LSIL class and dysplasia in
  ASC-H/HSIL.
- **Public sets:** SIPaKMeD, Herlev and RIVA, used for the encoder benchmark and offered to the atypia probe.

## Pipeline
| Step | Method | Key settings |
|---|---|---|
| QC | Tissue mask on a thumbnail; blur and foreground filters per 256 µm tile | `qc.*` |
| Detect | Ensemble of the internal YOLOv8-seg (squamous) and Cellpose-SAM; NMS de-duplication | `detect.backend=ensemble` |
| Crops | Cell-centred 96 µm crops at 0.286 µm/px, never rescaled to the bbox; 192 µm context for groups | `crops.*` |
| Morph | Area, N:C ratio, shape, stain and focus features | — |
| Embed | UNI2-h, frozen; CLS + mean-patch tokens (3072-d); 48 µm centre crop | `embed.encoder=uni2h fov_um=48` |
| Batch | PCA 128, then a correction chosen automatically: Harmony on `scan_batch` | `batch.method=auto` |
| Compartments | Small objects (< 60 µm²: RBCs, leukocytes, bare nuclei) clustered separately (`S`) from cell-sized objects (`E`) | `cluster.compartments` |
| Cluster | Slide-balanced 1M subsample → kNN graph (k=30) → Leiden L1. L2 within each L1 at the finest resolution with bootstrap ARI ≥ 0.75, else flagged `unstable`. Other cells assigned by kNN vote | `cluster.*` |
| Rare | kNN distance, LOF, isolation forest and morphometric outliers within L1; top 0.2% | `rare.*` |
| Atypia | Linear probe on embeddings (3-tier cells, plus public data where it improves LOSO), behind a cell-vs-background gate. C chosen by leave-one-slide-out within-slide AUROC | `atypia.*` |
| Naming | CONCH zero-shot names, shown only if they separate abnormal from benign proxy cells (AUROC ≥ 0.7) | `naming.*` |
| Review | Exemplars (typical / boundary / outlier). Purity check: accept when the Wilson 95% lower bound ≥ 0.80 on random batches (29/30). Candidate list. Active-learning queue: TypiClust cold start (40 labels), then Cluster-Margin / likely-rare / k-center. Slide view with a pan/zoom WSI viewer (Deep Zoom tiles, detection outlines); optional "cell only" crops masked by the detection polygon (dilated 1 µm) | `review.*`, `active.*` |
| Map | UMAP (k=30, min_dist 0.1, on L2-normalised batch-corrected embeddings) for ~350k cells: all bundle cells, 150k random, ≥ 300 per L2; held-out cells excluded. A second, 3-D UMAP of the same cells backs the 2D/3D toggle (`review-map --only-3d` adds it to an existing map). Display only; clustering does not use it | `review.map.*` |
| Propagate | Logistic regression on embeddings: reviewed cells (weight 5) plus 200 samples per accepted cluster. Cells outside labelled clusters are labelled at p ≥ 0.6; cells where the model disagrees at p ≥ 0.9 are flagged | `propagate.*` |

## Results (full cohort; no pathologist validation yet)
- **Scale:**
  - 70.1M objects: 34% `E`, 66% `S`;
  - 13 L1 / 122 L2 clusters;
  - 140k rare candidates.
- **Wall time on `free`:**
  - detect ~1.5 days, crops ~1.5 days, embed ~3 days (~530 GPU-h);
  - batch 4.8 h, cluster 1.2 h, atypia 1.9 h;
  - propagation ~8 min.
- **Detector** (full run; centroid recall = annotated cell centre inside a detection):

  | Annotation set | Recall |
  |---|---|
  | 3-tier benign / atypical / dysplasia | 0.87 / 0.88 / 0.87 |
  | cx validation, squamous | 0.81 |
  | crowded / multiple-cell annotations | 0.70–0.75 |

  Abnormal cells are not under-detected. The earlier 0.35 was box IoU ≥ 0.5 against partial boxes, which mostly
  measures box shape. Precision is not measurable (annotations are partial).

- **Encoder** (pilot, 10 slides): frozen UNI2-h beat the alternatives on clustering.

  | Benchmark | UNI2-h | CytoFM | Phikon-v2 | Virchow2 | CONCH | DINOv2 |
  |---|---|---|---|---|---|---|
  | Composite score | 0.489 | 0.479 | 0.471 | 0.466 | 0.459 | 0.450 |

  | Pilot clustering | UNI2-h | CytoFM |
  |---|---|---|
  | L2 AMI | 0.32 | 0.14 |
  | Purity | 0.84 | 0.70 |
  | Max atypia enrichment | 25.6× | 14.6× |

  Concatenating UNI2-h with CytoFM was worse than UNI2-h alone.
- **Slide effects:**
  - L2 clusters dominated by one slide: 0.8% (pilot without correction: 59%);
  - normalised top-slide fraction 0.09 (pilot 0.55);
  - Harmony lowered the same-slide kNN fraction from 0.57 to 0.50 (chance 0.30) with label kNN accuracy unchanged.
- **Proxy agreement** (1,663 labelled cells):
  - L1 AMI 0.21, purity 0.73; L2 AMI 0.15, purity 0.76.
  - Slide identity alone gives AMI 0.32 with these labels, so proxy AMI is weak evidence.
- **Atypia** (trained on the unverified 3-tier labels + public sets; validated on the trusted Honduras crops):
  - training LOSO within-slide AUROC 0.864 (HSIL 0.843; 0.849 without public data); gate AUROC 0.917;
  - **Honduras validation** (head only, `atypia_raw`, within-slide): HSIL vs NILM 0.998 (6 slides), SIL vs NILM
    0.920, LSIL vs NILM 0.903 (9 slides). Crop scale assumed 0.25 µm/px; whole-crop input gives the same result;
  - **cell gate:** `atypia_score = atypia_raw × clip(p_cell / t, 0, 1)`, where `t` keeps 95% of annotated cells
    (out-of-fold; `t` = 0.036). Gated score on Honduras, within-slide: HSIL vs NILM 0.988, SIL 0.915, LSIL 0.904;
    5% of HSIL crops fall below `t`. (The earlier multiplicative gate dropped HSIL vs NILM to 0.786.) The
    candidate queue uses the gated score;
  - 4 L2 clusters ≥ 5× enriched hold 51% of top-atypia cells in 5.8% of all cells (max 12.9×);
  - 38% of abnormal proxy cells fall in abnormal-enriched clusters.
- **CONCH zero-shot naming:** AUROC 0.50, so the names are hidden.
- **Active-learning simulation** (`al-sim`, slide-grouped folds, balanced accuracy, hybrid vs random):

  | Labels | 24 | 96 | 384 |
  |---|---|---|---|
  | L1 oracle | 0.49 vs 0.39 | 0.60 vs 0.54 | 0.69 vs 0.67 |
  | L2 oracle | 0.14 vs 0.10 | 0.26 vs 0.20 | 0.39 vs 0.36 |

  All 13 L1 classes were found by 96 labels. The proxy-label ceiling is 0.45. The gain is largest at small
  budgets and for rare classes.

## Key decisions
- **Frozen UNI2-h, no fine-tuning yet.**
  - It won the benchmark, including over the cytology-specific CytoFM.
  - There are no labels yet to show that adaptation helps. Permission to modify UNI2-h has been obtained;
    adaptation is planned once labels exist (Future work 6).
  - DINO+iBOT continued pretraining of CytoFM is implemented (`ssl`) but has not been run.
- **Fixed physical field of view.** Size is a diagnostic cue, so crops are never rescaled.
- **48 µm field of view.** It is best for single cells; groups get a 192 µm crop, which is not yet embedded.
- **Batch correction by scan batch, not by slide.** Correcting by slide would remove real between-slide biology.
  The correction is chosen automatically by leakage reduction while preserving label kNN accuracy.
- **Separate compartments.** Small objects are two-thirds of detections and would otherwise absorb epithelial
  phenotypes.
- **Slide-balanced subsample.** Dense or bloody slides should not define the clusters.
- **Stability-selected L2.** Clusters a reviewer sees should be reproducible; continua are flagged `unstable`.
- **Statistical purity gate** for cluster labels. Labels apply to about 500k cells on average, so acceptance needs
  an unbiased random-sample estimate.
- **Review on the cluster only.** Data never leaves DartFS, and the app reads WSI context live.

## Limitations
- None of the clusters or labels has been validated by a pathologist yet.
- Large L2 clusters may be mixed, and Bethesda mapping is untested.
- Detection misses ~12–19% of single cells and ~25–30% of cells in crowded groups.
- Conventional smears produce many debris, blood and obscured-material clusters; triage them first.
- Proxy labels are few and slide-confounded; the 3-tier set (probe training, benchmark) is of unverified origin.
  The trusted Honduras set is small (10 slides, 66 LSIL). No slide-level diagnoses exist.
- The atypia probe is trained on 10 in-house slides of unverified labels; its Honduras check covers 684 crops.
- Single site and single preparation type.

## Future work (priority order)
1. **Pathologist pilot** (`CYTOPATHOLOGIST.md`): debris triage, cluster purity, verification of the existing
   labels, slide impressions, open questions. Retrain the atypia probe on verified labels and
   re-check on the Honduras crops (`scripts/validate_atypia_honduras.py`).
2. **Held-out evaluation:** 300 uniformly random cells (`review.heldout_n`) are labelled blind in the app's
   Held-out tab and are never trained on (excluded from propagation, active learning and purity pools).
   `heldout-eval` scores propagated labels against them: coverage, accuracy, balanced accuracy, inter-reviewer κ.
3. **Measure the efficiency:** pathologist-minutes per cell covered, from the `audit` table timestamps, versus
   cell-by-cell labelling.
4. **Projection head** (supervised contrastive on reviewed labels) on the existing embeddings, then re-cluster.
   This takes hours, not a re-embed.
5. **Detector** (optional): add I-Chuang Liao's `yolo_seg_v6` to the ensemble, or fine-tune on her round
   annotations, if crowded-group recall matters.
6. **Adapt UNI2-h**, only if item 4 shows that the encoder is the limit:
   - Continued DINO+iBOT pretraining on our crops. The `ssl` step (curation, cytology augmentations, losses,
     layer decay) is built for CytoFM; port it to UNI2-h (ViT-H/14, SwiGLU, register tokens). UNI2-h ships
     without a DINO head, so warm up a new head on the frozen backbone first.
   - LoRA or the last few blocks only, with gradient checkpointing; a distillation term to the frozen UNI2-h
     limits forgetting.
   - Sample balanced across slides and scan batches, plus stain jitter, so scan-batch correction may become
     unnecessary.
   - Pilot on ~1M cells before re-embedding all 70M (~530 GPU-h).
   - Adopt only if it beats frozen UNI2-h on held-out accuracy, cluster purity, Honduras within-slide AUROC,
     scan-batch mixing and rare-cell yield.
   - Adapted weights are trained on patient data: keep them on DartFS, never publish them.
   - Supervised fine-tuning only once thousands of reviewed labels exist.
7. **Groups and sheets:** embed the 192 µm crops and cluster them separately.
8. **Generalisation:** liquid-based (ThinPrep/SurePath) slides and a second site; detector recall on abnormal cells.
9. **Outputs:** export propagated labels as a training set for classifiers and foundation models. A paper would
   most likely be an annotation-efficiency workflow paper, and needs items 1–3 first.
