# Cytopathologist tasks and open questions

Everything is done in the review app (`REVIEW_GUIDE.md`); someone with Discovery access can start it for the
reviewer. Each task below also produces evaluation data, because every action is timestamped in the app's audit
log.

## Tasks
| # | Task | Est. time | What it gives us |
|---|---|---|---|
| 1 | **Pilot session:** debris triage of the 13 L1 clusters and the obvious junk among the L2 clusters; review 2–3 slides; purity-check ~5 clusters; answer the questions below | 1 h | Removes non-diagnostic material from the queues; first purity and timing numbers |
| 2 | **Cluster review:** propose and purity-check the 122 L2 clusters, starting with atypia-enriched clusters; split mixed ones | 3–6 h | Cluster purity (the main efficiency claim); labels for millions of cells |
| 3 | **Candidates:** confirm or reject the top atypia and rare-cell candidates | 1–2 h | Rare-cell yield; validates the atypia probe |
| 4 | **Verify 3-tier labels:** spot-check ~50 cells, mostly "atypical" and "dysplasia" (Q2) | 0.5 h | Decides whether the 3-tier set can keep training the atypia probe and weighting the encoder benchmark |
| 5 | **Slide impressions** (Bethesda) for ~30 slides, including the 16 inferred positives (Q1) | 1–2 h | First slide-level ground truth (none exists) |
| 6 | **Label next:** ~200–400 cells from the active-learning queue | 1–2 h | Classifier training labels; real (not simulated) active-learning curve |
| 7 | **Held-out set:** ~300 uniformly random cells labelled blind in the Held-out tab, never used for training | 1 h | Unbiased accuracy of propagated labels |
| 8 | **Second reviewer** repeats task 2 on ~20 clusters, plus task 7 | 1–2 h | Inter-rater agreement |

## Open questions
Answers found in the source folders are noted; what remains is the question.

1. **Slide diagnoses.** No slide-level diagnosis exists for any of the 189 slides (none in the four source folders;
   `cx_20260513/HANDOFF.md` notes "no cytology diagnosis"). We infer the 16 "positive" WSIs in I-Chuang Liao's notes
   are 469506, 476693, 476701, 476818, 476821, 476824, 476879, 476881, 476889, 476897, 476908, 476913, 476915,
   476930, 476940, 477286 (the 15 3-tier slides + 469506). Is this right, what grade is each, and do screening
   records exist for the other 173?
2. **3-tier annotations** (benign / atypical / dysplasia, 15 slides, 2,007 cells). The same files are in Esther
   Jin's 2025 folder and in I-Chuang Liao's source folders (`positive_three tiered`). Each file has QuPath cell
   objects and 1–13 `Region*` areas, with no definitions. A cell-level match against her Honduras crops gives
   HSIL → dysplasia 11/12 and NILM → benign 2/4, atypical 2/4, so we read dysplasia ≈ HSIL and atypical ≈
   borderline/ASC. Who annotated these, and is that reading right (in particular, does "atypical" include LSIL)?
3. **Honduras crops** (NILM / LSIL / HSIL, 10 slides). Answered in part: they are YOLO detections from 1024 px
   tiles, sorted into class folders by I-Chuang Liao and reused as-is. There was no ASC folder, and her 4-class
   scheme sends ASC-US/ASC-H to "undetermined" with no Honduras cells. Were ASC cells excluded from the folders
   or folded into LSIL/HSIL? Can the curation be extended to more slides?
4. **Taxonomy.** The current classes are:
   - squamous: superficial, intermediate, parabasal, metaplastic, benign-unspecified;
   - glandular: endocervical, endometrial;
   - abnormal: ASC-US/LSIL, ASC-H/HSIL, dyskeratotic/SCC, AGC;
   - inflammatory: neutrophil, lymphocyte/histiocyte;
   - other: organism, RBC, debris/artifact.

   What should be split, merged or added? For example, should LSIL be separate from ASC-US, or koilocytes from LSIL?
5. **Rare targets.** Which rare cell types matter most to find (e.g. single HSIL cells, AGC, SCC, organisms)? This
   sets the priority of the rare-cell and atypia ranking.
6. **Groups and sheets.** Label them as a group type (e.g. "HSIL syncytial group") or by the dominant cell? They
   currently share the 48 µm single-cell crop. Earlier annotations used a separate group class ("Cluster of
   Squamous" in `Cervical_Cancer`; a "multiple squamous" annotation round in I-Chuang Liao's detector training).
7. **Context.** Is the 48 µm crop, plus 150 µm and 600 µm views on double-click, enough to call a cell?
8. **Purity threshold.** Clusters are accepted at a lower 95% bound of ≥ 80% (29 of 30 agree). Is that acceptable
   for benign and non-diagnostic classes, and should abnormal classes be stricter?
9. **Order of work.** L1 families first, then L2, or straight to L2?
10. **Non-diagnostic material.** Conventional smears give many blood, inflammation and debris clusters. Which of
    these is worth keeping as a separate class rather than "debris/artifact"?
11. **Time.** How many sessions are realistic? This decides how far tasks 2–8 can go.
