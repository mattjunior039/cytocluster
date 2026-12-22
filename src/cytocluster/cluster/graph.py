"""kNN graphs, Leiden / k-means clustering and kNN label transfer ("ingest") for millions of cells."""

from __future__ import annotations

import logging
import os
import sys

import numpy as np

from cytocluster.utils.common import l2norm

log = logging.getLogger(__name__)


def _faiss():
    """faiss module, or None to use the sklearn fallbacks.

    On macOS the pip wheels of faiss and torch each bundle libomp and segfault when both are loaded, so faiss is
    off there unless CYTOCLUSTER_FAISS=1 (the Mac is for development only; HPC/Linux uses faiss).
    CYTOCLUSTER_FAISS=0 disables it anywhere."""
    flag = os.environ.get("CYTOCLUSTER_FAISS")
    if flag == "0" or (sys.platform == "darwin" and flag != "1"):
        return None
    try:
        import faiss
    except ImportError:
        return None
    return faiss


def build_index(Xn: np.ndarray):
    """Inner-product index over L2-normalised rows (exact <=200k, HNSW above); None without faiss."""
    faiss = _faiss()
    if faiss is None:
        return None
    if len(Xn) <= 200_000:
        index = faiss.IndexFlatIP(Xn.shape[1])
    else:
        index = faiss.IndexHNSWFlat(Xn.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.add(Xn)
    return index


def search(index, Xn: np.ndarray, Q: np.ndarray, kk: int) -> tuple[np.ndarray, np.ndarray]:
    """(sim, idx) of the ``kk`` most similar rows of ``Xn`` for each row of ``Q`` (both L2-normalised)."""
    if index is not None:
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = max(64, 2 * kk)
        return index.search(Q, kk)
    from sklearn.neighbors import NearestNeighbors

    d, idx = NearestNeighbors(n_neighbors=kk, metric="cosine").fit(Xn).kneighbors(Q)
    return 1 - d, idx


def knn(X: np.ndarray, k: int, query: np.ndarray | None = None, exclude_self: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Cosine kNN. Uses FAISS (exact <=200k, HNSW above) when available, else sklearn."""
    Xn = np.ascontiguousarray(l2norm(X.astype(np.float32)))
    Q = Xn if query is None else np.ascontiguousarray(l2norm(query.astype(np.float32)))
    self_q = query is None and exclude_self
    kk = k + 1 if self_q else k
    kk = min(kk, len(Xn))
    sim, idx = search(build_index(Xn), Xn, Q, kk)
    if self_q:
        # drop self (first column usually; robust to ties)
        rows = np.arange(len(Q))[:, None]
        keep = idx != rows
        if keep[:, 0].sum() == 0:  # fast path: self is always first
            idx, sim = idx[:, 1:k + 1], sim[:, 1:k + 1]
        else:
            # rows where self is missing (duplicates / HNSW misses) drop their last neighbour instead
            keep[keep.all(1), -1] = False
            idx = idx[keep].reshape(len(Q), -1)[:, :k]
            sim = sim[keep].reshape(len(Q), -1)[:, :k]
    return idx.astype(np.int64), sim.astype(np.float32)


def leiden(idx: np.ndarray, sim: np.ndarray, resolution: float = 1.0, seed: int = 0, n_iterations: int = 2) -> np.ndarray:
    """Leiden (modularity with resolution == RB-configuration) on the symmetrised weighted kNN graph.

    Uses igraph's C implementation (10-20x faster than leidenalg; Scanpy's default flavour) with
    ``n_iterations`` refinement passes (-1 = until stable); leidenalg is the fallback."""
    n = len(idx)
    src = np.repeat(np.arange(n), idx.shape[1])
    dst = idx.ravel()
    w = np.clip(sim.ravel(), 1e-6, None)
    m = src < dst
    s2, d2, w2 = np.where(m, src, dst), np.where(m, dst, src), w
    key = s2.astype(np.int64) * n + d2
    _, first = np.unique(key, return_index=True)
    edges = np.stack([s2[first], d2[first]], 1)
    weights = w2[first]
    edges_ok = edges[:, 0] != edges[:, 1]
    edges, weights = edges[edges_ok], weights[edges_ok]
    try:
        import random

        import igraph as ig

        g = ig.Graph(n=n, edges=edges, directed=False)
        g.es["weight"] = weights
        if hasattr(g, "community_leiden"):
            ig.set_random_number_generator(random.Random(seed))
            part = g.community_leiden(objective_function="modularity", weights="weight", resolution=resolution,
                                      n_iterations=n_iterations)
            return np.asarray(part.membership)
        import leidenalg

        part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                        resolution_parameter=resolution, seed=seed, n_iterations=n_iterations)
        return np.asarray(part.membership)
    except ImportError:
        log.warning("leidenalg/igraph missing: falling back to Louvain (networkx)")
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_weighted_edges_from([(int(a), int(b), float(c)) for (a, b), c in zip(edges, weights)])
        comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
        lab = np.zeros(n, dtype=int)
        for i, c in enumerate(sorted(comms, key=len, reverse=True)):
            lab[list(c)] = i
        return lab


def kmeans(X: np.ndarray, k: int, seed: int = 0, niter: int = 25, nredo: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means, best of ``nredo`` random restarts. Returns (labels, centroids)."""
    Xn = np.ascontiguousarray(l2norm(X.astype(np.float32)))
    faiss = _faiss()
    if faiss is not None:
        km = faiss.Kmeans(Xn.shape[1], k, niter=niter, nredo=nredo, seed=seed, spherical=True, verbose=False,
                          max_points_per_centroid=max(256, len(Xn) // k + 1))
        km.train(Xn)
        _, lab = km.index.search(Xn, 1)
        return lab[:, 0].astype(int), km.centroids
    else:
        from sklearn.cluster import KMeans, MiniBatchKMeans

        Est = KMeans if len(Xn) < 50_000 else MiniBatchKMeans
        km = Est(k, random_state=seed, n_init=nredo).fit(Xn)
        return km.labels_.astype(int), l2norm(km.cluster_centers_)


def relabel_by_size(lab: np.ndarray) -> np.ndarray:
    ids, counts = np.unique(lab, return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    lut = {old: new for new, old in enumerate(order)}
    return np.vectorize(lut.get)(lab) if len(lab) else lab


def ingest(X_ref: np.ndarray, lab_ref: np.ndarray, X_new: np.ndarray, k: int = 15, chunk: int = 200_000,
           rows: np.ndarray | None = None):
    """Assign new cells to reference clusters by similarity-weighted kNN vote. Returns (labels, confidence).

    ``X_new`` may be a memmap: only ``X_new[rows]`` (all rows by default) is read, one chunk at a time, and the
    reference index is built once."""
    n = len(X_new) if rows is None else len(rows)
    labs = np.empty(n, dtype=np.int64)
    conf = np.empty(n, dtype=np.float32)
    uniq, lab_i = np.unique(lab_ref, return_inverse=True)
    Xn = np.ascontiguousarray(l2norm(np.asarray(X_ref, dtype=np.float32)))
    index, kk = build_index(Xn), min(k, len(Xn))
    for s in range(0, n, chunk):
        q = X_new[s: s + chunk] if rows is None else X_new[rows[s: s + chunk]]
        sim, idx = search(index, Xn, np.ascontiguousarray(l2norm(np.asarray(q, dtype=np.float32))), kk)
        w = np.exp(sim / 0.1)
        votes = np.zeros((len(idx), len(uniq)), dtype=np.float32)
        np.add.at(votes, (np.repeat(np.arange(len(idx)), idx.shape[1]), lab_i[idx].ravel()), w.ravel())
        j = votes.argmax(1)
        labs[s: s + len(idx)] = j
        conf[s: s + len(idx)] = votes[np.arange(len(j)), j] / votes.sum(1)
    return uniq[labs], conf
