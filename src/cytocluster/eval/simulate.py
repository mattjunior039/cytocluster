"""Simulated-oracle evaluation of the cluster-review workflow (no pathologist time needed).

A proxy-labelled set (public datasets, GeoJSON labels) plays the pathologist. We measure how many image
views the cluster workflow needs to label cells at a given accuracy, versus labelling random individual cells
with the same budget and propagating by kNN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from cytocluster.review.select import purity_sample, typical_exemplars
from cytocluster.review.stats import purity_decision
from cytocluster.utils.common import l2norm


def simulate_cluster_review(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, n_exemplars: int = 12,
                            purity_n: int = 30, accept_lower: float = 0.80, reject_upper: float = 0.60,
                            max_rounds: int = 3, seed: int = 0, propagate_k: int = 15) -> dict:
    Xn = l2norm(X.astype(np.float32))
    y = np.asarray(y).astype(str)
    assigned = np.full(len(y), None, dtype=object)
    views = 0
    decisions = {}
    for c in np.unique(clusters):
        members = np.flatnonzero(clusters == c)
        ex = members[typical_exemplars(Xn[members], n_exemplars, seed)]
        views += len(ex)
        label = pd.Series(y[ex]).mode().iloc[0]
        seen = ex.copy()
        agree = n = 0
        decision = "more"
        for r in range(max_rounds):
            s = purity_sample(members, purity_n, seed + r, exclude=seen)
            if len(s) == 0:
                break
            seen = np.concatenate([seen, s])
            views += len(s)
            agree += int((y[s] == label).sum())
            n += len(s)
            decision = purity_decision(agree, n, accept_lower, reject_upper)
            if decision != "more":
                break
        if decision == "more" and len(np.setdiff1d(members, seen)) == 0:
            decision = "exhaustive"  # small cluster: every member was reviewed individually
        decisions[c] = decision
        if decision == "accept":
            assigned[members] = label
        # reviewed cells always get their true (oracle) label
        assigned[seen] = y[seen]
    lab = assigned != None  # noqa: E711
    direct_cov = float(lab.mean())
    direct_acc = float((assigned[lab] == y[lab]).mean()) if lab.any() else 0.0
    pred = assigned.copy()
    if lab.any() and (~lab).any():
        knn = KNeighborsClassifier(min(propagate_k, lab.sum()), metric="cosine").fit(Xn[lab], assigned[lab].astype(str))
        pred[~lab] = knn.predict(Xn[~lab])
    pred = pred.astype(str)
    return {
        "views": int(views),
        "n_clusters": int(len(decisions)),
        "frac_clusters_accepted": float(np.mean([d == "accept" for d in decisions.values()])),
        "frac_clusters_resolved": float(np.mean([d in ("accept", "exhaustive") for d in decisions.values()])),
        "direct_coverage": direct_cov,
        "direct_accuracy": direct_acc,
        "final_bacc": float(balanced_accuracy_score(y, pred)),
        "final_macro_f1": float(f1_score(y, pred, average="macro")),
    }


def random_labelling_baseline(X: np.ndarray, y: np.ndarray, budget: int, seed: int = 0, k: int = 15) -> dict:
    rng = np.random.default_rng(seed)
    Xn = l2norm(X.astype(np.float32))
    y = np.asarray(y).astype(str)
    idx = rng.choice(len(y), min(budget, len(y)), replace=False)
    knn = KNeighborsClassifier(min(k, len(idx)), metric="cosine").fit(Xn[idx], y[idx])
    pred = knn.predict(Xn)
    pred[idx] = y[idx]
    return {"views": int(len(idx)), "final_bacc": float(balanced_accuracy_score(y, pred)),
            "final_macro_f1": float(f1_score(y, pred, average="macro"))}


def effort_curve(X: np.ndarray, y: np.ndarray, cluster_fn, ks=(8, 16, 32, 64, 128), seed: int = 0, **kw) -> pd.DataFrame:
    """Cluster workflow at several granularities vs random labelling at matched budgets."""
    rows = []
    for k in ks:
        if k >= len(X):
            continue
        cl = cluster_fn(X, k)
        r = simulate_cluster_review(X, y, cl, seed=seed, **kw)
        rows.append({"method": "cluster_review", "k": k, **r})
        b = random_labelling_baseline(X, y, r["views"], seed)
        rows.append({"method": "random_cells", "k": k, **b})
    return pd.DataFrame(rows)
