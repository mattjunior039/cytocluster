"""Choosing which cells a pathologist sees for each cluster.

* typical: TypiClust-style — split the cluster into m sub-groups (k-means) and take the most typical cell
  (highest inverse mean kNN distance) of each, giving diverse but representative exemplars
* boundary: smallest margin between similarity to own centroid and the nearest other centroid
* purity: uniform random sample (unbiased estimate for the Wilson acceptance test)
* outliers: farthest from the centroid (checks the cluster's tail)
"""

from __future__ import annotations

import numpy as np

from cytocluster.utils.common import l2norm


def typicality(X: np.ndarray, k: int = 20) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(X) - 1)
    if k < 1:
        return np.ones(len(X))
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return 1.0 / (d[:, 1:].mean(1) + 1e-8)


def typical_exemplars(X: np.ndarray, m: int, seed: int = 0, max_n: int = 20000) -> np.ndarray:
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(seed)
    pool = np.arange(len(X))
    if len(pool) > max_n:
        pool = rng.choice(pool, max_n, replace=False)
    Xp = X[pool]
    m = min(m, len(Xp))
    if m == 0:
        return np.zeros(0, dtype=int)
    lab = KMeans(m, n_init=3, random_state=seed).fit_predict(Xp) if m > 1 else np.zeros(len(Xp), int)
    typ = typicality(Xp)
    out = []
    for j in range(m):
        ii = np.flatnonzero(lab == j)
        if len(ii):
            out.append(pool[ii[np.argmax(typ[ii])]])
    return np.array(out, dtype=int)


def centroids(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = np.unique(labels)
    C = np.stack([X[labels == i].mean(0) for i in ids])
    return ids, l2norm(C)


def boundary_exemplars(X: np.ndarray, labels: np.ndarray, cluster, m: int, seed: int = 0,
                       cents: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    ids, C = cents if cents is not None else centroids(X, labels)
    ids = np.asarray(ids)
    members = np.flatnonzero(labels == cluster)
    if len(members) == 0 or len(ids) < 2:
        return np.zeros(0, dtype=int)
    S = l2norm(X[members]) @ C.T
    own = S[:, np.flatnonzero(ids == cluster)[0]]
    S[:, ids == cluster] = -np.inf
    margin = own - S.max(1)
    return members[np.argsort(margin)[:m]]


def purity_sample(members: np.ndarray, n: int, seed: int = 0, exclude: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pool = members if exclude is None else np.setdiff1d(members, exclude)
    return rng.choice(pool, min(n, len(pool)), replace=False)


def outlier_exemplars(X: np.ndarray, members: np.ndarray, m: int) -> np.ndarray:
    Xm = l2norm(X[members])
    c = l2norm(Xm.mean(0, keepdims=True))
    return members[np.argsort(Xm @ c.T[:, 0])[:m]]
