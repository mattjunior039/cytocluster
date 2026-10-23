"""Rare / atypical cell scoring (abnormal cells are rare in Pap smears and get absorbed by big clusters).

Scores are computed within each L1 cluster (contextual outliers: "an unusual intermediate cell") and globally,
then rank-aggregated:
  knn_dist  mean cosine distance to k nearest neighbours
  lof       Local Outlier Factor
  iforest   Isolation Forest
  morph     robust |z| of Bethesda-relevant morphometrics (nuclear size, N/C, hyperchromasia, irregularity)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MORPH_KEYS = ["nuc_area_um2", "nc_ratio", "nuc_hema_mean", "nuc_texture_std", "nuc_solidity", "cyto_r_over_b"]
MORPH_SIGN = {"nuc_solidity": -1}  # irregular nuclear contour = low solidity


def _pct(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    return rankdata(x) / len(x)


def lof_from_graph(idx: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Local Outlier Factor (Breunig 2000) from a precomputed kNN graph (rows sorted by distance).
    Equals sklearn's LocalOutlierFactor on the same graph, without its brute-force O(n^2) neighbour search."""
    kdist = dist[:, -1]
    reach = np.maximum(dist, kdist[idx])
    lrd = 1.0 / (reach.mean(1) + 1e-10)
    return lrd[idx].mean(1) / lrd


def morph_score(m: pd.DataFrame) -> np.ndarray:
    cols = [c for c in MORPH_KEYS if c in m]
    if not cols:
        return np.zeros(len(m))
    zs = []
    for c in cols:
        v = m[c].to_numpy(dtype=float)
        med = np.nanmedian(v)
        mad = np.nanmedian(np.abs(v - med)) * 1.4826 + 1e-9
        z = (v - med) / mad * MORPH_SIGN.get(c, 1)
        zs.append(np.clip(z, 0, None))  # only "more abnormal" direction
    return np.nan_to_num(np.nanmax(np.stack(zs, 1), 1))


def score_block(Z: np.ndarray, morph: pd.DataFrame | None, methods: list[str], k: int, seed: int = 0) -> dict:
    from cytocluster.cluster.graph import knn

    out = {}
    if ("knn_dist" in methods or "lof" in methods) and len(Z) > 1:
        idx, sim = knn(Z, min(k, len(Z) - 1))  # one (faiss) graph serves both scores
        dist = np.clip(1.0 - sim.astype(np.float64), 0.0, None)
        if "knn_dist" in methods:
            out["knn_dist"] = dist.mean(1)
        if "lof" in methods and len(Z) > k + 1:
            out["lof"] = lof_from_graph(idx, dist)
    if "iforest" in methods:
        from sklearn.ensemble import IsolationForest

        out["iforest"] = -IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Z).score_samples(Z)
    if "morph" in methods and morph is not None:
        out["morph"] = morph_score(morph)
    return out


def rare_scores(Z: np.ndarray, l1: np.ndarray, morph: pd.DataFrame | None, cfg) -> pd.DataFrame:
    r = cfg.rare
    methods = list(r.methods)
    n = len(Z)
    res = {m: np.zeros(n) for m in methods}
    # contextual (within L1) scores
    for c in np.unique(l1):
        ii = np.flatnonzero(l1 == c)
        if len(ii) < r.min_l1_size:
            continue
        sc = score_block(Z[ii], morph.iloc[ii] if morph is not None else None, methods, r.knn, cfg.run.seed)
        for m, v in sc.items():
            res[m][ii] = _pct(v)
    # global score helps for cells far from everything
    g = score_block(Z, None, [m for m in methods if m in ("knn_dist",)], r.knn, cfg.run.seed)
    df = pd.DataFrame({f"rare_{m}": v for m, v in res.items()})
    if "knn_dist" in g:
        df["rare_global_knn"] = _pct(g["knn_dist"])
    df["rare_score"] = df.mean(axis=1)
    thr = np.quantile(df.rare_score, 1 - r.top_frac)
    df["rare_candidate"] = df.rare_score >= thr
    return df
