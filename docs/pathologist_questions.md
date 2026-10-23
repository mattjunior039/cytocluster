# Questions for the cytopathologist

No pathologist is available at the start of the project. Questions 1, 2 (partly) and 4 (partly) were answered from file records; see `data_facts.md`. Ask the rest at the end-of-project review, together with the cluster review itself.

| # | Status |
|---|---|
| 1 | **Answered**: conventional smears; Aperio AT2 ×2; one cohort (Honduras) |
| 2 | **Partial**: 16 known-positive slides; the other 173 are unknown. Ask whether they are screening-negative. |
| 3 | **Partial**: data suggest dysplasia ≈ HSIL and benign = NILM; "atypical" is unresolved |
| 4 | **Partial**: model-detected, then human-curated into classes (inferred) |
| 5–11 | Open; defaults in `configs/default.yaml` / `configs/taxonomy.yaml` are used until then |

## Material
1. What is the preparation type of the 189 slides: ThinPrep, SurePath or conventional smear? Do they come from one site or scanner, or several?
2. Do any slides have known final diagnoses (NILM / ASC-US / LSIL / ASC-H / HSIL / SCC / AGC)? Slide-level diagnoses alone would let us check that abnormal clusters are enriched in abnormal slides.
3. The existing annotations use **benign / atypical / dysplasia**. How should these map to Bethesda? Is "atypical" ASC-US, ASC-H, or both? Is "dysplasia" LSIL, HSIL, or both?
4. The *Honduras* image set carries class names with a confidence suffix. Were those labels assigned by a person or by a model?

## Taxonomy (`configs/taxonomy.yaml`)
5. Is our cell-type list (superficial, intermediate, parabasal, metaplastic, endocervical, endometrial, koilocyte, LSIL, HSIL, SCC, AGC, histiocyte, neutrophil, lymphocyte, organisms, debris/artifact, groups) the right level of detail? What should be added or merged?
6. Which **rare** cell types matter most to find (e.g. HSIL singles, AGC, SCC, organisms)? These drive the rare-cell ranking.
7. Should cell groups and sheets be labelled as a group type (e.g. "HSIL syncytial group") or by their dominant cell?

## Review protocol
8. Each cell is shown at 64 µm and 96 µm fields of view. Is that enough context? Do you also need a lower-magnification view?
9. A cluster label is accepted when about 29 of 30 random cells agree (lower 95% bound ≥ 80%). Is 80% the right purity for a *starting* label set, or should it be stricter for abnormal classes?
10. How much time could you spend: about 1 h per session, several sessions? This decides how many clusters (around 100–300) we present.
11. Would you prefer to label at the family level first (L1, about 20–40 clusters) and then refine (L2), or to go straight to fine phenotypes?
