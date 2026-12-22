"""Two-level clustering with bootstrap-stability model selection.

L1  coarse phenotypes (Leiden at fixed resolution, or k-means) on a slide-stratified subsample
L2  within each L1 cluster: Leiden resolution sweep; the finest resolution whose bootstrap ARI >= target is kept
All cells are then mapped to (L1, L2) by kNN ingest from the subsample.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from cytocluster.cluster.graph import ingest, kmeans, knn, leiden, relabel_by_size

log = logging.getLogger(__name__)


def balanced_quota(cap: np.ndarray, n: int) -> np.ndarray:
    """Water-filling: give every group the same quota, capped at what it has, until ``n`` items are allocated."""
    cap = np.asarray(cap, dtype=int)
    if cap.sum() <= n:
        return cap.copy()
    lo, hi = 0, int(cap.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(cap, mid).sum() <= n:
            lo = mid
        else:
            hi = mid - 1
    q = np.minimum(cap, lo)
    q[np.flatnonzero(cap > q)[: n - q.sum()]] += 1
    return q


def stratified_subsample(meta: pd.DataFrame, n: int, by: str = "slide_uid", max_per: int | None = None,
                         seed: int = 0) -> np.ndarray:
    """Positional indices of a slide-balanced subsample of up to ``n`` rows. Every group gets an equal share
    (small groups contribute all their rows; the spare budget is shared equally by the others), so cell-dense
    slides cannot dominate. ``max_per`` is an optional hard cap per group."""
    rng = np.random.default_rng(seed)
    groups = list(meta.groupby(by, sort=True).indices.values())
    if not groups:
        return np.zeros(0, int)
    sizes = np.array([len(ii) for ii in groups])
    cap = np.minimum(sizes, int(max_per)) if max_per else sizes
    quota = balanced_quota(cap, n)
    sel = np.concatenate([rng.choice(ii, q, replace=False) for ii, q in zip(groups, quota)])
    return np.sort(sel)


def cluster_once(Z: np.ndarray, method: str, k_or_res: float, knn_k: int, seed: int, leiden_iter: int = 2) -> np.ndarray:
    if method == "kmeans":
        return kmeans(Z, int(k_or_res), seed)[0]
    idx, sim = knn(Z, knn_k)
    return leiden(idx, sim, k_or_res, seed, leiden_iter)


def _cluster_sub(Z: np.ndarray, sub: np.ndarray, method: str, param: float, knn_k: int, seed: int,
                 leiden_iter: int = 2) -> np.ndarray:
    return cluster_once(Z[sub], method, param, knn_k, seed, leiden_iter)


def _capped(fn, threads: int, *args):
    """Run ``fn`` with BLAS/OpenMP (incl. faiss) capped at ``threads`` threads. Without the cap every worker
    process spawns one thread per CPU and parallel faiss searches oversubscribe the allocation badly."""
    with threadpool_limits(limits=max(1, threads)):
        return fn(*args)


def _run_parallel(fn, arglists: list[tuple], n_jobs: int) -> list:
    if n_jobs <= 1 or len(arglists) <= 1:
        return [fn(*a) for a in arglists]
    w = min(n_jobs, len(arglists))
    return Parallel(n_jobs=w)(delayed(_capped)(fn, n_jobs // w, *a) for a in arglists)


def n_jobs_default() -> int:
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))


def boot_subsets(n: int, B: int, frac: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n, int(frac * n), replace=False)) for _ in range(B)]


def bootstrap_stability(Z: np.ndarray, ref: np.ndarray, method: str, param: float, knn_k: int, B: int,
                        frac: float, seed: int, n_jobs: int = 1, leiden_iter: int = 2,
                        graphs: list | None = None) -> tuple[float, dict]:
    """Mean ARI between the reference partition and partitions of bootstrap subsamples (on shared cells),
    plus per-cluster mean best-match Jaccard (Hennig 2007). Bootstraps run in parallel if ``n_jobs`` > 1.
    ``graphs``: precomputed kNN graphs of the ``boot_subsets(len(Z), B, frac, seed)`` subsamples (Leiden only)."""
    subs = boot_subsets(len(Z), B, frac, seed)
    if graphs is not None:
        labs = [leiden(idx, sim, param, seed + 1000 + b, leiden_iter) for b, (idx, sim) in enumerate(graphs)]
    else:
        labs = _run_parallel(_cluster_sub, [(Z, sub, method, param, knn_k, seed + 1000 + b, leiden_iter)
                                            for b, sub in enumerate(subs)], n_jobs)
    aris = []
    jac = {c: [] for c in np.unique(ref)}
    for sub, lab in zip(subs, labs):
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


def _fit_l2(Zm: np.ndarray, name: str, resolutions, knn_k: int, min_size: int, B: int, frac: float,
            target: float, seed: int, leiden_iter: int = 2, floor: float | None = None,
            tol: float = 0.02) -> tuple[list, list, list]:
    """L2 resolution sweep inside one L1 cluster -> (labels, stability rows, sweep rows).

    The finest resolution with bootstrap ARI >= ``target`` is kept (``stable=True``). Morphology is often a
    continuum, so if none reaches the target but the best ARI is >= ``floor`` the coarsest resolution within
    ``tol`` of the best ARI is kept as a review split (``stable=False``); otherwise the cluster is not split.
    The kNN graphs (full + bootstrap subsamples) are built once and reused for every resolution."""
    cands, sweep_rows = [], []
    g0, boot = knn(Zm, knn_k), None
    for res in resolutions:
        lab = merge_small(Zm, leiden(*g0, res, seed, leiden_iter), min_size)
        k = len(np.unique(lab))
        if k <= 1:
            sweep_rows.append({"l1": name, "res": res, "k": k, "ari": 1.0})
            continue
        if boot is None:
            boot = [knn(Zm[s], knn_k) for s in boot_subsets(len(Zm), B, frac, seed)]
        ari, jac = bootstrap_stability(Zm, lab, "leiden", res, knn_k, B, frac, seed, leiden_iter=leiden_iter,
                                       graphs=boot)
        sweep_rows.append({"l1": name, "res": res, "k": k, "ari": ari})
        cands.append((res, lab, ari, jac))
    stable = [c for c in cands if c[2] >= target]
    best = stable[-1] if stable else None
    if best is None and cands and floor is not None:
        top = max(c[2] for c in cands)
        if top >= floor:
            best = next(c for c in cands if c[2] >= top - tol)
    if best is None:
        return [f"{name}.00"] * len(Zm), [{"level": 2, "cluster": f"{name}.00", "jaccard": np.nan,
                                            "level_ari": np.nan, "size": len(Zm), "stable": False}], sweep_rows
    res, raw, ari, raw_jac = best
    lab = relabel_by_size(raw)
    # Jaccard is keyed by the pre-relabel ids
    jac = {x: raw_jac.get(raw[np.argmax(lab == x)], np.nan) for x in np.unique(lab)}
    stab = [{"level": 2, "cluster": f"{name}.{x:02d}", "jaccard": jac.get(x, np.nan), "level_ari": ari,
             "size": int((lab == x).sum()), "resolution": res, "stable": bool(stable)} for x in np.unique(lab)]
    return [f"{name}.{x:02d}" for x in lab], stab, sweep_rows


def fit_hierarchy(Z: np.ndarray, cfg, n_jobs: int | None = None,
                  prefix: str = "C") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cluster the subsample. Returns (per-cell labels, per-cluster stability table, L2 resolution sweep).
    Cluster ids are ``<prefix><L1:02d>.<L2:02d>``.

    Leiden is single-threaded, so independent runs (L1 bootstraps; the L2 sweeps of different L1 clusters) are
    spread over ``n_jobs`` processes (default: SLURM_CPUS_PER_TASK). Results do not depend on ``n_jobs``."""
    c = cfg.cluster
    seed = int(cfg.run.seed)
    n_jobs = n_jobs or n_jobs_default()
    it = int(c.get("leiden_iterations", 2))
    method = c.l1_method
    p1 = c.l1_k if method == "kmeans" else c.l1_resolution
    l1 = relabel_by_size(merge_small(Z, cluster_once(Z, method, p1, c.knn, seed, it), c.min_cluster_size))
    log.info("L1: %d clusters; running %d bootstraps on %d workers", len(np.unique(l1)), c.bootstrap, n_jobs)
    ari1, jac1 = bootstrap_stability(Z, l1, method, p1, c.knn, c.bootstrap, c.bootstrap_frac, seed, n_jobs, it)
    log.info("L1: %d clusters, bootstrap ARI %.3f", len(np.unique(l1)), ari1)
    stab = [{"level": 1, "cluster": f"{prefix}{a:02d}", "jaccard": jac1[a], "level_ari": ari1, "size": int((l1 == a).sum())}
            for a in np.unique(l1)]
    l2 = np.empty(len(Z), dtype=object)
    todo = []
    for a in np.unique(l1):
        m = np.flatnonzero(l1 == a)
        if len(m) < c.l2_min_cells:
            l2[m] = f"{prefix}{a:02d}.00"
        else:
            todo.append((a, m))
    todo.sort(key=lambda t: -len(t[1]))  # largest first for better load balance
    args = (list(c.l2_resolutions), c.knn, c.min_cluster_size, max(3, c.bootstrap // 2), c.bootstrap_frac,
            c.stability_target, seed, it, c.get("stability_floor"))
    outs = _run_parallel(_fit_l2, [(Z[m], f"{prefix}{a:02d}", *args) for a, m in todo], n_jobs)
    sweep_rows = []
    for (a, m), (lab, st, sw) in sorted(zip(todo, outs), key=lambda t: t[0][0]):
        l2[m] = lab
        stab += st
        sweep_rows += sw
        log.info("L2 %s%02d: %d sub-clusters", prefix, a, len(set(lab)))
    cells = pd.DataFrame({"l1": [f"{prefix}{a:02d}" for a in l1], "l2": l2})
    sweep = pd.DataFrame(sweep_rows, columns=["l1", "res", "k", "ari"])
    stab = pd.DataFrame(stab).sort_values(["level", "cluster"], kind="stable").reset_index(drop=True)
    return cells, stab, sweep


def assign_all(Z_ref: np.ndarray, ref_labels: pd.DataFrame, Z_all: np.ndarray, k: int = 15,
               rows: np.ndarray | None = None) -> pd.DataFrame:
    """kNN-assign ``Z_all`` (or ``Z_all[rows]``; may be a memmap, read in chunks) to the reference's L2 clusters."""
    l2, conf = ingest(Z_ref, ref_labels.l2.to_numpy().astype(str), Z_all, k, rows=rows)
    u, inv = np.unique(l2, return_inverse=True)
    l1 = np.array([s.split(".")[0] for s in u], dtype=object)[inv]
    return pd.DataFrame({"l1": l1, "l2": u.astype(object)[inv], "assign_conf": conf})
