"""Merge tree over L2 clusters (average-linkage on cosine distance of centroids) for merge suggestions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree

from cytocluster.utils.common import l2norm


def cluster_centroids(Z: np.ndarray, labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    ids = sorted(pd.unique(labels))
    return ids, l2norm(np.stack([Z[labels == i].mean(0) for i in ids]))


def merge_tree(ids: list[str], C: np.ndarray) -> dict:
    if len(ids) == 1:
        return {"name": ids[0], "dist": 0.0}
    L = linkage(C, method="average", metric="cosine")
    root = to_tree(L)

    def rec(node):
        if node.is_leaf():
            return {"name": ids[node.id], "dist": 0.0}
        return {"dist": float(node.dist), "children": [rec(node.left), rec(node.right)]}

    return rec(root)


def nearest_neighbours(ids: list[str], C: np.ndarray, k: int = 3) -> pd.DataFrame:
    S = C @ C.T
    np.fill_diagonal(S, -np.inf)
    rows = []
    for i, c in enumerate(ids):
        for j in np.argsort(-S[i])[:k]:
            if np.isfinite(S[i, j]):
                rows.append({"cluster": c, "neighbour": ids[j], "cos_sim": float(S[i, j])})
    return pd.DataFrame(rows)


def save_tree(tree: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(tree, f, indent=1)
