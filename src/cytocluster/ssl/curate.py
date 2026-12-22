"""Balanced hierarchical k-means curation of SSL training cells (Vo et al. 2024 / DINOv2 data curation).

Pap smears are dominated by benign intermediate/superficial cells; uniform sampling would teach the encoder
mostly those. Two-level k-means on base-encoder embeddings, then equal budget per top-level cluster and per
sub-cluster, flattens the distribution so rare phenotypes are seen far more often.
"""

from __future__ import annotations

import numpy as np

from cytocluster.cluster.graph import kmeans


def hierarchical_kmeans(X: np.ndarray, k1: int, k2: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    l1, _ = kmeans(X, min(k1, len(X)), seed, nredo=1)
    l2 = np.zeros(len(X), dtype=int)
    for c in np.unique(l1):
        ii = np.flatnonzero(l1 == c)
        kk = max(1, min(k2, len(ii) // 20))
        l2[ii] = kmeans(X[ii], kk, seed, nredo=1)[0] if kk > 1 else 0
    return l1, l2


def balanced_sample(l1: np.ndarray, l2: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Equal allocation across l1 clusters, then across their l2 sub-clusters (water-filling for small ones)."""
    rng = np.random.default_rng(seed)

    def waterfill(sizes: np.ndarray, budget: int) -> np.ndarray:
        alloc = np.zeros(len(sizes), dtype=int)
        remaining = budget
        open_ = np.ones(len(sizes), bool)
        while remaining > 0 and open_.any():
            share = max(1, remaining // open_.sum())
            for i in np.flatnonzero(open_):
                take = min(share, sizes[i] - alloc[i], remaining)
                alloc[i] += take
                remaining -= take
                if alloc[i] >= sizes[i]:
                    open_[i] = False
                if remaining <= 0:
                    break
        return alloc

    c1 = np.unique(l1)
    sizes1 = np.array([(l1 == c).sum() for c in c1])
    alloc1 = waterfill(sizes1, min(n, len(l1)))
    out = []
    for c, a in zip(c1, alloc1):
        ii = np.flatnonzero(l1 == c)
        c2 = np.unique(l2[ii])
        sizes2 = np.array([(l2[ii] == s).sum() for s in c2])
        alloc2 = waterfill(sizes2, a)
        for s, b in zip(c2, alloc2):
            jj = ii[l2[ii] == s]
            out.append(rng.choice(jj, b, replace=False))
    return np.sort(np.concatenate(out)) if out else np.zeros(0, int)


def curate(X: np.ndarray, n: int, seed: int = 0, k1: int | None = None, k2: int = 20) -> np.ndarray:
    k1 = k1 or int(np.clip(np.sqrt(len(X) / 50), 10, 1000))
    l1, l2 = hierarchical_kmeans(X, k1, k2, seed)
    return balanced_sample(l1, l2, n, seed)
