"""Cluster report cards: size, slide spread, stability, morphometric signature, proxy-label composition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cytocluster.morph.features import FEATURES


def slide_entropy(slides: pd.Series) -> float:
    p = slides.value_counts(normalize=True).values
    if len(p) <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def report_cards(cells: pd.DataFrame, level: str, stability: pd.DataFrame | None = None,
                 n_slides_total: int | None = None) -> pd.DataFrame:
    """``cells`` needs slide_uid, the cluster column ``level`` and optionally morph FEATURES, ``label`` and ``rare_score``."""
    feats = [f for f in FEATURES if f in cells]
    gmed = cells[feats].median() if feats else None
    giqr = (cells[feats].quantile(0.75) - cells[feats].quantile(0.25)).replace(0, np.nan) if feats else None
    rows = []
    n_slides_total = n_slides_total or cells.slide_uid.nunique()
    pos = cells.slide_status.eq("positive") if "slide_status" in cells else None
    pos_base = float(pos.mean()) if pos is not None else 0.0
    slide_tot = cells.slide_uid.value_counts()
    aty_hi = cells.atypia_score.quantile(0.99) if "atypia_score" in cells else None
    for cid, g in cells.groupby(level):
        vc = g.slide_uid.value_counts()
        share = vc / slide_tot.reindex(vc.index)  # fraction of each slide's cells that fall in this cluster
        r = {
            "cluster": cid,
            "level": level,
            "compartment": str(cid)[:1],
            "size": len(g),
            "frac_cells": len(g) / len(cells),
            "n_slides": g.slide_uid.nunique(),
            "frac_slides": g.slide_uid.nunique() / max(n_slides_total, 1),
            "slide_entropy": slide_entropy(g.slide_uid),
            "top_slide_frac": float(vc.iloc[0] / len(g)),
            # slide-size-adjusted dominance: unaffected by one slide simply having many more cells
            "top_slide_frac_norm": float(share.max() / share.sum()),
        }
        if pos is not None and pos_base > 0:
            # weak slide-level signal: abnormal phenotypes should be over-represented in known-positive slides
            fp = float(pos.loc[g.index].mean())
            r["frac_positive_slides"] = fp
            r["positive_enrichment"] = fp / pos_base
        if "is_group" in g:
            r["frac_groups"] = float(g.is_group.mean())
        if "assign_conf" in g:
            r["assign_conf_mean"] = float(g.assign_conf.mean())
        if "rare_score" in g:
            r["rare_score_mean"] = float(g.rare_score.mean())
        if aty_hi is not None:
            r["atypia_mean"] = float(g.atypia_score.mean())
            # share of the cluster in the top 1% of atypia scores overall (1.0 = no enrichment)
            r["atypia_enrichment"] = float((g.atypia_score > aty_hi).mean() / 0.01)
        if feats:
            med = g[feats].median()
            for f in feats:
                r[f"med_{f}"] = float(med[f])
                r[f"z_{f}"] = float((med[f] - gmed[f]) / giqr[f]) if np.isfinite(giqr[f]) else np.nan
        if "label" in g and g.label.notna().any():
            vc = g.label.dropna().value_counts()
            r["proxy_n"] = int(vc.sum())
            r["proxy_top"] = vc.index[0]
            r["proxy_top_frac"] = float(vc.iloc[0] / vc.sum())
            r["proxy_counts"] = "; ".join(f"{k}:{v}" for k, v in vc.items())
        rows.append(r)
    df = pd.DataFrame(rows)
    if stability is not None and len(stability):
        df = df.merge(stability[["cluster", "jaccard"]], on="cluster", how="left")
    # warnings a reviewer should see
    df["flag_single_slide"] = df.top_slide_frac_norm > 0.5
    if "jaccard" in df:
        df["flag_unstable"] = df.jaccard < 0.6
    return df.sort_values("size", ascending=False).reset_index(drop=True)


def signature_text(row: pd.Series, top: int = 4) -> str:
    """Short human-readable morphometric signature, e.g. 'nc_ratio ↑↑, nuc_area_um2 ↑'."""
    zs = {k[2:]: v for k, v in row.items() if k.startswith("z_") and pd.notna(v)}
    items = sorted(zs.items(), key=lambda kv: -abs(kv[1]))[:top]
    out = []
    for k, v in items:
        if abs(v) < 0.5:
            continue
        arrow = ("↑" if v > 0 else "↓") * (2 if abs(v) > 1.5 else 1)
        out.append(f"{k} {arrow}")
    return ", ".join(out) or "typical"
