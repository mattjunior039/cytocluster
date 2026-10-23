# Cohort facts (from file records, Oct 2026)

No pathologist is available for this project, so the start-up questions in `pathologist_questions.md` were answered as far as possible from existing material:
- the SVS headers (all 189 slides);
- slide thumbnails;
- the `cx_20260513` and `Pipeline_New` records.

Slide identifiers are deliberately left out of this file. The slide-level list lives in `secure/slide_status.csv`, which is not committed.

## Material
| Question | Answer | Evidence |
|---|---|---|
| Preparation | **Conventional Pap smears** (not ThinPrep/SurePath) | Thumbnails show material smeared across the whole slide, with streaks, thick areas, blood and air bubbles; no 13–20 mm LBC circle. The scan area is about 50 × 24 mm. |
| Scanner | **Aperio AT2**, two units: 138 slides on scanner 1, 51 on scanner 2 | `ScanScope ID` in the SVS header |
| Magnification | 40×, MPP 0.2521 (scanner 1) / 0.2526 (scanner 2) | SVS header |
| Scan profile | "Faintly Stained" 99, "Very Faintly Stained" 4, default 86 | `aperio.Parmset` |
| Scan dates | Jan–Mar 2022 | SVS header |
| Origin | Honduras screening material, scanned at Dartmouth | cx_20260513 README/CLAUDE.md |

**Batch key** = `scanner × scan profile` (5 combinations), stored as `scan_batch` by `cytocluster manifest`.

## Slide-level diagnoses
- **16 slides are known positive**:
  - the 15 slides with three-tier annotations;
  - one slide from the original "positive WSI" folder that has Honduras LSIL/HSIL crops.
- The other 173 slides have **no diagnosis**. They are probably mostly NILM but are unconfirmed, so their status is `unknown`, not `negative`.
- Use: cluster cards show `positive_enrichment`, the fraction of a cluster's cells that come from known-positive slides divided by the cohort-wide fraction. Abnormal phenotypes should come out above 1. This is a weak signal.
- **Confounding:** 11 of the 16 positive slides were scanned on scanner 1 with the "Faintly Stained" profile. Batch correction keyed on `scan_batch` could remove part of the real signal. `batch.method=auto` already checks label preservation. Also compare `positive_enrichment` with and without correction.

## Label schemes
| Source | Classes | Provenance (inferred) |
|---|---|---|
| Three-tier GeoJSON (15 slides, 2,007 cells) | benign / atypical / dysplasia | Hand-drawn QuPath polygons, nucleus-sized. Most likely a cytopathologist. |
| "Honduras" crops (684 cells, 10 slides) | NILM / LSIL / HSIL | Detected by YOLO: the `c` suffix is the detector confidence, with minimum exactly 0.25, the YOLO default threshold. The class was assigned by **human curation into folders** ("curated crops" in the cx docs). Treat these as weak labels. |
| cx `annotations/` | squamous / non-squamous, N/C masks | Detector-training annotations; no grades |

**Crosswalk.** Only 11 tiles share locations between the two schemes, so the overlap is small.
- HSIL crops fall in tiles with dysplasia polygons 106 times and atypical polygons 33 times.
- NILM crops fall in tiles with benign 10, atypical 5 and dysplasia 4.
- Per slide, HSIL crop counts track dysplasia counts: the two slides richest in dysplasia hold 213 of the 240 HSIL crops.

Working mapping, used only for evaluation and never for training targets:
- **benign → NILM**
- **dysplasia → HSIL-leaning SIL**
- **atypical → ASC (ASC-US/ASC-H) or LSIL, left unresolved**

## Implications for the pipeline
- **Conventional smears** carry more overlap, thick areas, blood, inflammation and obscuring material than LBC. Expect many group/sheet detections and debris clusters. The taxonomy keeps "groups" and "debris/artifact" as first-class labels, and QC should be strict on blur and thickness.
- **Faint staining** in more than half the slides calls for colour augmentation during SSL and the scanner × profile batch key. Stain normalisation should not be applied at embedding time, because it can alter chromatin cues.
- **Positive-slide enrichment** is the main in-domain validation signal besides the three-tier cells.

## Still unanswered (for the end-of-project review)
These need a person:
- the exact Bethesda meaning of "atypical";
- whether the 173 unlabelled slides are screening-negative;
- the taxonomy granularity;
- the purity threshold for abnormal classes.

See `pathologist_questions.md`.
