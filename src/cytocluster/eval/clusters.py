"""Label-free and weak-label quality metrics for a clustering run, comparable across runs and encoder variants.

Proxy labels (pathologist annotations matched to detected cells) cover only a small, biased fraction of
cells, so they are used for *relative* comparisons: agreement (AMI), purity of the clusters a reviewer
would label by majority vote, and how concentrated abnormal cells are. Slide leakage measures how much
clusters reflect slides (scanner, stain, preparation) rather than phenotypes.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score

ABNORMAL = re.compile(r"hsil|lsil|asc|scc|carcinoma|dysplas|agc|atyp|koilo|dyskera|malig", re.I)


def is_abnormal(labels: pd.Series) -> pd.Series:
    return labels.astype(str).str.contains(ABNORMAL) & ~labels.astype(str).str.contains("benign|nilm|normal", case=False)


def slide_leakage(cl: pd.DataFrame, level: str) -> dict:
    """Size-weighted slide dominance of clusters, adjusted for slide size (0 = slides mixed evenly)."""
    tot = cl.slide_uid.value_counts()
    ct = pd.crosstab(cl[level], cl.slide_uid)
    share = ct / tot.reindex(ct.columns).to_numpy()  # fraction of each slide's cells in the cluster
    norm = share.max(1) / share.sum(1)
    size = ct.sum(1)
    n_sl = len(tot)
    return {
        f"{level}_top_slide_frac_norm": float(np.average(norm, weights=size)),
        f"{level}_frac_single_slide": float(size[norm > 0.5].sum() / size.sum()),  # cells in slide-specific clusters
        f"{level}_chance": 1.0 / n_sl,
    }


def label_metrics(lab: pd.DataFrame, level: str) -> dict:
    """``lab``: cells with proxy ``label`` and the cluster column ``level``."""
    out = {f"{level}_ami": float(adjusted_mutual_info_score(lab.label, lab[level]))}
    ct = pd.crosstab(lab[level], lab.label)
    out[f"{level}_purity"] = float(ct.max(1).sum() / ct.values.sum())
    ab = is_abnormal(lab.label)
    if ab.any() and (~ab).any():
        out[f"{level}_ami_abnormal"] = float(adjusted_mutual_info_score(ab, lab[level]))
        # recall of abnormal cells inside clusters where abnormal cells are >= 2x their base rate
        rate = ab.groupby(lab[level]).mean()
        hot = rate.index[rate >= 2 * ab.mean()]
        out[f"{level}_abnormal_in_enriched"] = float(lab[level][ab].isin(hot).mean())
        out[f"{level}_enriched_clusters"] = int(len(hot))
    return out


def per_label_table(lab: pd.DataFrame, level: str) -> pd.DataFrame:
    """For each proxy label: #cells, #clusters holding 80% of them, and the best cluster's precision/recall."""
    rows = []
    for name, g in lab.groupby("label"):
        vc = g[level].value_counts()
        n80 = int(np.searchsorted(vc.cumsum().to_numpy(), 0.8 * len(g)) + 1)
        sizes = lab[level].value_counts()
        prec = (vc / sizes.reindex(vc.index)).sort_values(ascending=False)
        best = prec.index[0]
        rows.append({"label": name, "n": len(g), "abnormal": bool(is_abnormal(pd.Series([name]))[0]),
                     f"{level}_n80": n80, f"{level}_best": best, f"{level}_best_precision": float(prec.iloc[0]),
                     f"{level}_best_recall": float(vc[best] / len(g))})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def evaluate(cl: pd.DataFrame, proxy: pd.DataFrame | None = None, atypia: pd.DataFrame | None = None,
             top_pct: float = 0.01) -> tuple[dict, pd.DataFrame | None]:
    """``cl``: cluster/cells.parquet (cell_id, slide_uid, l1, l2[, compartment]). Returns (summary, per-label table)."""
    s: dict = {"n_cells": len(cl), "n_slides": int(cl.slide_uid.nunique()),
               "n_l1": int(cl.l1.nunique()), "n_l2": int(cl.l2.nunique())}
    if "compartment" in cl:
        for c, g in cl.groupby("compartment"):
            s[f"frac_{c}"] = len(g) / len(cl)
    for lv in ("l1", "l2"):
        s.update(slide_leakage(cl, lv))
    table = None
    if proxy is not None and len(proxy):
        lab = cl.merge(proxy[["cell_id", "label"]].dropna(), on="cell_id")
        s["n_labelled"] = len(lab)
        if len(lab) and lab.label.nunique() > 1:
            for lv in ("l1", "l2"):
                s.update(label_metrics(lab, lv))
            if "compartment" in lab:
                s["labelled_frac_E"] = float((lab.compartment == "E").mean())
                e = lab[lab.compartment == "E"]
                if len(e) and e.label.nunique() > 1:
                    s.update({f"E_{k}": v for k, v in label_metrics(e, "l2").items()})
            table = per_label_table(lab, "l2").merge(per_label_table(lab, "l1"), on=["label", "n", "abnormal"])
    if atypia is not None and len(atypia):
        a = cl[["cell_id", "l2"]].merge(atypia[["cell_id", "atypia_score"]], on="cell_id")
        hi = a.atypia_score >= a.atypia_score.quantile(1 - top_pct)
        enr = hi.groupby(a.l2).mean() / top_pct
        size = a.l2.value_counts().reindex(enr.index)
        s["atypia_max_l2_enrichment"] = float(enr.max())
        s["atypia_l2_ge5x"] = int((enr >= 5).sum())
        # share of the top-1% atypia cells that sit in clusters enriched >= 5x (they can be reviewed as groups)
        s["atypia_top_in_ge5x"] = float(hi[a.l2.isin(enr.index[enr >= 5])].sum() / max(hi.sum(), 1))
        s["atypia_ge5x_cells"] = int(size[enr >= 5].sum())
    return s, table
