# Cytopathologist tasks and open questions

Everything is done in the review app (`REVIEW_GUIDE.md`); someone with Discovery access can start it for the
reviewer. Each task below also produces evaluation data, because every action is timestamped in the app's audit
log.

## Tasks
| # | Task | Est. time | What it gives us |
|---|---|---|---|
| 1 | **Pilot session:** debris triage of the 13 L1 clusters and the obvious junk among the L2 clusters; review 2–3 slides; purity-check ~5 clusters; answer the questions below | 1 h | Removes non-diagnostic material from the queues; first purity and timing numbers |
| 2 | **Cluster review:** propose and purity-check the 122 L2 clusters, starting with atypia-enriched clusters; split mixed ones | 3–6 h | Cluster purity (the main efficiency claim); labels for millions of cells |
| 3 | **Candidates:** confirm or reject the top atypia and rare-cell candidates, especially on the 16 known-positive slides | 1–2 h | Rare-cell yield; validates the atypia probe |
| 4 | **Slide impressions** (Bethesda) for the known-positive slides plus ~20 undiagnosed slides | 1–2 h | Slide-level ground truth; checks whether the undiagnosed slides are NILM |
| 5 | **Label next:** ~200–400 cells from the active-learning queue | 1–2 h | Classifier training labels; real (not simulated) active-learning curve |
| 6 | **Held-out set:** ~300 uniformly random cells labelled blind, never used for training. The export is still to be built | 1 h | Unbiased accuracy of propagated labels |
| 7 | **Second reviewer** repeats task 2 on ~20 clusters, plus task 6 | 1–2 h | Inter-rater agreement |

## Open questions
1. **Undiagnosed slides.** 16 slides are known positive. Are the other 173 screening-negative, and do final
   Bethesda diagnoses exist for any of them?
2. **Existing 3-tier annotations** (benign / atypical / dysplasia, QuPath, 15 slides). Is "atypical" ASC-US, ASC-H
   or LSIL? Is "dysplasia" LSIL, HSIL or both? Who annotated them? We currently map atypical → ASC-US/LSIL and
   dysplasia → ASC-H/HSIL.
3. **Honduras crops** (NILM / LSIL / HSIL). We infer these were YOLO detections sorted into classes by a person.
   Is that right?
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
   currently share the 48 µm single-cell crop.
7. **Context.** Is the 48 µm crop, plus 150 µm and 600 µm views on double-click, enough to call a cell?
8. **Purity threshold.** Clusters are accepted at a lower 95% bound of ≥ 80% (29 of 30 agree). Is that acceptable
   for benign and non-diagnostic classes, and should abnormal classes be stricter?
9. **Order of work.** L1 families first, then L2, or straight to L2?
10. **Non-diagnostic material.** Conventional smears give many blood, inflammation and debris clusters. Which of
    these is worth keeping as a separate class rather than "debris/artifact"?
11. **Time.** How many sessions are realistic? This decides how far tasks 2–7 can go.
