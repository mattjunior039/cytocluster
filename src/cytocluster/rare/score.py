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


def score_block_ref(Z: np.ndarray, methods: list[str], k: int, ref_n: int, seed: int = 0,
                    chunk: int = 500_000) -> dict:
    """Cohort-scale variant of ``score_block``: kNN distance / LOF / iForest of every row relative to a random
    reference sample of ``ref_n`` rows (reference rows exclude themselves). Memory and time are linear in n."""
    from cytocluster.cluster.graph import _faiss, knn
    from cytocluster.utils.common import l2norm

    n = len(Z)
    ref = np.sort(np.random.default_rng(seed).choice(n, ref_n, replace=False))
    R = np.ascontiguousarray(l2norm(np.asarray(Z[ref], np.float32)))
    out = {}
    if "knn_dist" in methods or "lof" in methods:
        ridx, rsim = knn(R, k)
        rdist = np.clip(1.0 - rsim.astype(np.float64), 0.0, None)
        kdist = rdist[:, -1]
        lrd_ref = 1.0 / (np.maximum(rdist, kdist[ridx]).mean(1) + 1e-10)
        faiss = _faiss()
        if faiss is not None:
            index = faiss.IndexHNSWFlat(R.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = max(64, 2 * (k + 1))
            index.add(R)
            search = lambda Q: index.search(Q, k + 1)  # noqa: E731
        else:
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(R)

            def search(Q):
                d, i = nn.kneighbors(Q)
                return 1 - d, i
        ref_pos = np.full(n, -1, np.int64)
        ref_pos[ref] = np.arange(ref_n)
        kd, lof = np.empty(n), np.empty(n)
        for s in range(0, n, chunk):
            Q = np.ascontiguousarray(l2norm(np.asarray(Z[s: s + chunk], np.float32)))
            sim, idx = search(Q)
            own = ref_pos[s: s + len(Q)]
            keep = idx != own[:, None]                        # a reference row drops itself ...
            keep[keep.all(1), -1] = False                     # ... every other row drops its (k+1)-th neighbour
            idx = idx[keep].reshape(len(Q), k)
            dist = np.clip(1.0 - sim[keep].reshape(len(Q), k).astype(np.float64), 0.0, None)
            kd[s: s + len(Q)] = dist.mean(1)
            lrd_q = 1.0 / (np.maximum(dist, kdist[idx]).mean(1) + 1e-10)
            lof[s: s + len(Q)] = lrd_ref[idx].mean(1) / lrd_q
        if "knn_dist" in methods:
            out["knn_dist"] = kd
        if "lof" in methods:
            out["lof"] = lof
    if "iforest" in methods:
        from sklearn.ensemble import IsolationForest

        f = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(R)
        out["iforest"] = np.concatenate([-f.score_samples(l2norm(np.asarray(Z[s: s + chunk], np.float32)))
                                         for s in range(0, n, chunk)])
    return out


def score_block(Z: np.ndarray, morph: pd.DataFrame | None, methods: list[str], k: int, seed: int = 0,
                ref_max: int | None = None) -> dict:
    """Outlier scores of the rows of ``Z``. Blocks larger than ``ref_max`` are scored against a reference sample."""
    from cytocluster.cluster.graph import knn

    if ref_max and len(Z) > ref_max:
        out = score_block_ref(Z, methods, k, int(ref_max), seed)
        if "morph" in methods and morph is not None:
            out["morph"] = morph_score(morph)
        return out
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
        sc = score_block(Z[ii], morph.iloc[ii] if morph is not None else None, methods, r.knn, cfg.run.seed,
                         r.get("ref_max"))
        for m, v in sc.items():
            res[m][ii] = _pct(v)
    # global score helps for cells far from everything
    g = score_block(Z, None, [m for m in methods if m in ("knn_dist",)], r.knn, cfg.run.seed, r.get("ref_max"))
    df = pd.DataFrame({f"rare_{m}": v for m, v in res.items()})
    if "knn_dist" in g:
        df["rare_global_knn"] = _pct(g["knn_dist"])
    df["rare_score"] = df.mean(axis=1)
    thr = np.quantile(df.rare_score, 1 - r.top_frac)
    df["rare_candidate"] = df.rare_score >= thr
    return df
