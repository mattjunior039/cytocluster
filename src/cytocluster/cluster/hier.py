"""Two-level clustering with bootstrap-stability model selection.

L1  coarse phenotypes (Leiden at fixed resolution, or k-means) on a slide-stratified subsample
L2  within each L1 cluster: Leiden resolution sweep; the finest resolution whose bootstrap ARI >= target is kept
All cells are then mapped to (L1, L2) by kNN ingest from the subsample.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cytocluster.cluster.graph import ingest, kmeans, knn, leiden, relabel_by_size

log = logging.getLogger(__name__)


def stratified_subsample(meta: pd.DataFrame, n: int, by: str = "slide_uid", max_per: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = meta.groupby(by).indices
    per = max(1, min(max_per, n // max(len(groups), 1)))
    picked = []
    for _, ii in groups.items():
        picked.append(rng.choice(ii, min(per, len(ii)), replace=False))
    sel = np.concatenate(picked) if picked else np.zeros(0, int)
    if len(sel) < n:  # top up from the remainder
        rest = np.setdiff1d(np.arange(len(meta)), sel)
        sel = np.concatenate([sel, rng.choice(rest, min(n - len(sel), len(rest)), replace=False)])
    return np.sort(sel)


def cluster_once(Z: np.ndarray, method: str, k_or_res: float, knn_k: int, seed: int) -> np.ndarray:
    if method == "kmeans":
        return kmeans(Z, int(k_or_res), seed)[0]
    idx, sim = knn(Z, knn_k)
    return leiden(idx, sim, k_or_res, seed)


def bootstrap_stability(Z: np.ndarray, ref: np.ndarray, method: str, param: float, knn_k: int, B: int,
                        frac: float, seed: int) -> tuple[float, dict]:
    """Mean ARI between the reference partition and partitions of bootstrap subsamples (on shared cells),
    plus per-cluster mean best-match Jaccard (Hennig 2007)."""
    rng = np.random.default_rng(seed)
    aris = []
    jac = {c: [] for c in np.unique(ref)}
    for b in range(B):
        sub = np.sort(rng.choice(len(Z), int(frac * len(Z)), replace=False))
        lab = cluster_once(Z[sub], method, param, knn_k, seed + 1000 + b)
        r = ref[sub]
        aris.append(adjusted_rand_score(r, lab))
        ct = pd.crosstab(r, lab)
        n = ct.values.astype(float)
        J = n / (n.sum(1, keepdims=True) + n.sum(0, keepdims=True) - n)
        for c, v in zip(ct.index, J.max(1)):
            jac[c].append(float(v))
    return float(np.mean(aris)), {c: float(np.mean(v)) if v else np.nan for c, v in jac.items()}


def merge_small(Z: np.ndarray, lab: np.ndarray, min_size: int) -> np.ndarray:
    lab = lab.copy()
    while True:
        ids, cnt = np.unique(lab, return_counts=True)
        small = ids[cnt < min_size]
        if len(small) == 0 or len(ids) <= 1:
            return lab
        big = ids[cnt >= min_size]
        if len(big) == 0:
            return np.zeros_like(lab)
        C = np.stack([Z[lab == i].mean(0) for i in big])
        for s in small:
            m = lab == s
            d = ((Z[m].mean(0)[None] - C) ** 2).sum(-1)
            lab[m] = big[np.argmin(d)]


def fit_hierarchy(Z: np.ndarray, cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cluster the subsample. Returns (per-cell labels, per-cluster stability table, L2 resolution sweep)."""
    c = cfg.cluster
    seed = int(cfg.run.seed)
    method = c.l1_method
    p1 = c.l1_k if method == "kmeans" else c.l1_resolution
    l1 = relabel_by_size(merge_small(Z, cluster_once(Z, method, p1, c.knn, seed), c.min_cluster_size))
    ari1, jac1 = bootstrap_stability(Z, l1, method, p1, c.knn, c.bootstrap, c.bootstrap_frac, seed)
    log.info("L1: %d clusters, bootstrap ARI %.3f", len(np.unique(l1)), ari1)
    stab = [{"level": 1, "cluster": f"C{a:02d}", "jaccard": jac1[a], "level_ari": ari1, "size": int((l1 == a).sum())}
            for a in np.unique(l1)]
    l2 = np.empty(len(Z), dtype=object)
    sweep_rows = []
    for a in np.unique(l1):
        m = np.flatnonzero(l1 == a)
        name = f"C{a:02d}"
        if len(m) < c.l2_min_cells:
            l2[m] = f"{name}.00"
            continue
        Zm = Z[m]
        best = None
        for res in c.l2_resolutions:
            lab = merge_small(Zm, cluster_once(Zm, "leiden", res, c.knn, seed), c.min_cluster_size)
            k = len(np.unique(lab))
            if k <= 1:
                sweep_rows.append({"l1": name, "res": res, "k": k, "ari": 1.0})
                continue
            ari, jac = bootstrap_stability(Zm, lab, "leiden", res, c.knn, max(3, c.bootstrap // 2), c.bootstrap_frac, seed)
            sweep_rows.append({"l1": name, "res": res, "k": k, "ari": ari})
            if ari >= c.stability_target:
                best = (res, relabel_by_size(lab), ari, jac)
        if best is None:
            l2[m] = f"{name}.00"
            stab.append({"level": 2, "cluster": f"{name}.00", "jaccard": np.nan, "level_ari": np.nan, "size": len(m)})
        else:
            res, lab, ari, jac = best
            l2[m] = [f"{name}.{x:02d}" for x in lab]
            for x in np.unique(lab):
                stab.append({"level": 2, "cluster": f"{name}.{x:02d}", "jaccard": jac.get(x, np.nan), "level_ari": ari,
                             "size": int((lab == x).sum()), "resolution": res})
        log.info("L2 %s: %d sub-clusters", name, len(set(l2[m])))
    cells = pd.DataFrame({"l1": [f"C{a:02d}" for a in l1], "l2": l2})
    sweep = pd.DataFrame(sweep_rows, columns=["l1", "res", "k", "ari"])
    return cells, pd.DataFrame(stab), sweep


def assign_all(Z_ref: np.ndarray, ref_labels: pd.DataFrame, Z_all: np.ndarray, k: int = 15) -> pd.DataFrame:
    l2, conf = ingest(Z_ref, ref_labels.l2.to_numpy().astype(str), Z_all, k)
    return pd.DataFrame({"l1": [s.split(".")[0] for s in l2], "l2": l2, "assign_conf": conf})
