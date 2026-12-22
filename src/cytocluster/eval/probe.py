"""Embedding quality metrics (all slide/patient-grouped to avoid leakage).

* kNN (DINO weighted vote, cosine, temperature T) excluding neighbours from the query's own group
* linear probe with StratifiedGroupKFold
* clustering agreement (NMI/ARI/purity) and rare-class recall
* slide leakage: how much more often neighbours come from the same slide than chance
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
)

from cytocluster.utils.common import l2norm


def _topk_neighbours(X: np.ndarray, k: int, groups: np.ndarray | None = None, chunk: int = 2048,
                     exclude_self: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Cosine top-k neighbours (brute force, chunked). Same-group neighbours excluded if ``groups`` given."""
    Xn = l2norm(X.astype(np.float32))
    n = len(Xn)
    k = min(k, n - 1)
    idx = np.zeros((n, k), dtype=np.int64)
    sim = np.zeros((n, k), dtype=np.float32)
    for s in range(0, n, chunk):
        S = Xn[s: s + chunk] @ Xn.T
        rows = np.arange(s, min(s + chunk, n))
        if exclude_self:
            S[np.arange(len(rows)), rows] = -np.inf
        if groups is not None:
            S[groups[rows][:, None] == groups[None, :]] = -np.inf
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        o = np.argsort(-ps, axis=1)
        idx[s: s + len(rows)] = np.take_along_axis(part, o, 1)
        sim[s: s + len(rows)] = np.take_along_axis(ps, o, 1)
    return idx, sim


def knn_predict(X: np.ndarray, yi: np.ndarray, groups: np.ndarray | None, k: int = 20, T: float = 0.07) -> np.ndarray:
    """Weighted-vote kNN predictions (integer labels ``yi``), excluding same-group neighbours."""
    idx, sim = _topk_neighbours(X, k, groups)
    kk = idx.shape[1]
    w = np.exp(sim / T)
    w[~np.isfinite(sim)] = 0
    votes = np.zeros((len(X), int(yi.max()) + 1))
    np.add.at(votes, (np.repeat(np.arange(len(X)), kk), yi[idx].ravel()), w.ravel())
    return votes.argmax(1)


def paired_bacc_drop(y: np.ndarray, pred_ref: np.ndarray, pred_new: np.ndarray, n_boot: int = 1000,
                     seed: int = 0) -> tuple[float, float, float]:
    """bAcc(ref) - bAcc(new) with a paired, class-stratified bootstrap 90% CI -> (drop, lo, hi)."""
    rng = np.random.default_rng(seed)
    drop = balanced_accuracy_score(y, pred_ref) - balanced_accuracy_score(y, pred_new)
    by_cls = [np.flatnonzero(y == c) for c in np.unique(y)]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(ix, len(ix)) for ix in by_cls])
        boots[b] = balanced_accuracy_score(y[i], pred_ref[i]) - balanced_accuracy_score(y[i], pred_new[i])
    lo, hi = np.quantile(boots, [0.05, 0.95])
    return float(drop), float(lo), float(hi)


def knn_eval(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None, ks=(10, 20, 100, 200), T: float = 0.07) -> dict:
    classes, yi = np.unique(y, return_inverse=True)
    kmax = max(ks)
    idx, sim = _topk_neighbours(X, kmax, groups)
    out = {}
    for k in ks:
        kk = min(k, idx.shape[1])
        w = np.exp(sim[:, :kk] / T)
        w[~np.isfinite(sim[:, :kk])] = 0
        votes = np.zeros((len(X), len(classes)))
        np.add.at(votes, (np.repeat(np.arange(len(X)), kk), yi[idx[:, :kk]].ravel()), w.ravel())
        pred = votes.argmax(1)
        out[f"knn{k}_bacc"] = balanced_accuracy_score(yi, pred)
        out[f"knn{k}_f1"] = f1_score(yi, pred, average="macro")
    return out


def linear_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None, n_splits: int = 5, C: float = 1.0,
                 seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classes, yi = np.unique(y, return_inverse=True)
    if groups is not None and len(np.unique(groups)) >= n_splits:
        splits = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, yi, groups)
    else:
        splits = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, yi)
    pred = np.full(len(y), -1)
    for tr, te in splits:
        if len(np.unique(yi[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
        clf.fit(X[tr], yi[tr])
        pred[te] = clf.predict(X[te])
    m = pred >= 0
    rec = {f"recall_{c}": float((pred[m & (yi == i)] == i).mean()) if (m & (yi == i)).any() else np.nan
           for i, c in enumerate(classes)}
    return {"lin_bacc": balanced_accuracy_score(yi[m], pred[m]), "lin_f1": f1_score(yi[m], pred[m], average="macro"),
            **{f"lin_{k}": v for k, v in rec.items()}}


def purity(y: np.ndarray, c: np.ndarray) -> float:
    df = pd.crosstab(c, y)
    return float(df.max(axis=1).sum() / df.values.sum())


def rare_class_recall(y: np.ndarray, c: np.ndarray, max_prev: float = 0.1) -> dict:
    """For each class with prevalence <= ``max_prev``: fraction of its cells in clusters where it is the majority."""
    ct = pd.crosstab(c, y)
    maj = ct.idxmax(1)
    out = {}
    prev = pd.Series(y).value_counts(normalize=True)
    for cls, p in prev.items():
        if p <= max_prev:
            cl = maj.index[maj == cls]
            out[f"rare_recall_{cls}"] = float(ct.loc[cl, cls].sum() / ct[cls].sum()) if len(cl) else 0.0
    return out


def cluster_eval(X: np.ndarray, y: np.ndarray, ks=(8, 16, 32), seed: int = 0) -> dict:
    from sklearn.cluster import KMeans

    Xn = l2norm(X.astype(np.float32))
    out = {}
    for k in ks:
        if k >= len(X):
            continue
        c = KMeans(k, n_init=4, random_state=seed).fit_predict(Xn)
        out[f"k{k}_nmi"] = normalized_mutual_info_score(y, c)
        out[f"k{k}_ari"] = adjusted_rand_score(y, c)
        out[f"k{k}_purity"] = purity(y, c)
        for kk, v in rare_class_recall(y, c).items():
            out[f"k{k}_{kk}"] = v
    return out


def slide_leakage(X: np.ndarray, slides: np.ndarray, k: int = 20) -> dict:
    """Ratio of observed same-slide neighbour fraction to chance (1 = no slide signal; higher = batch effect)."""
    idx, _ = _topk_neighbours(X, k)
    same = (slides[idx] == slides[:, None]).mean()
    p = pd.Series(slides).value_counts(normalize=True).values
    chance = float((p ** 2).sum())
    return {"same_slide_frac": float(same), "same_slide_chance": chance, "slide_leakage": float(same / max(chance, 1e-9))}
