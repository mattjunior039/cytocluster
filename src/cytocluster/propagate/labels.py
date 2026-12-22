"""Propagating reviewed labels to all cells and auditing label noise.

* cluster labels accepted in review are assigned to all members
* cell-level labels (purity votes, rare-cell decisions) are spread over the kNN graph
  (Zhou et al. label spreading: F <- alpha*S*F + (1-alpha)*Y), giving a calibrated-ish confidence
* Cleanlab flags reviewed labels that disagree with an out-of-fold classifier (possible review errors)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cytocluster.cluster.graph import knn


def label_spreading(Z: np.ndarray, seeds: pd.Series, k: int = 15, alpha: float = 0.9, n_iter: int = 30,
                    idx: np.ndarray | None = None, sim: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list]:
    """``seeds``: Series aligned to Z with a label or NaN. Returns (pred labels, confidence, classes)."""
    classes = sorted(seeds.dropna().unique())
    n = len(Z)
    if idx is None:
        idx, sim = knn(Z, k)
    w = np.clip(sim, 0, None).ravel()
    W = sp.csr_matrix((w, (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, n))
    W = W.maximum(W.T)
    d = np.asarray(W.sum(1)).ravel()
    dinv = sp.diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    S = dinv @ W @ dinv
    Y = np.zeros((n, len(classes)), dtype=np.float32)
    lut = {c: i for i, c in enumerate(classes)}
    lab = seeds.to_numpy()
    for i, v in enumerate(lab):
        if isinstance(v, str) or (v is not None and not (isinstance(v, float) and np.isnan(v))):
            Y[i, lut[v]] = 1
    F = Y.copy()
    for _ in range(n_iter):
        F = alpha * (S @ F) + (1 - alpha) * Y
    tot = F.sum(1, keepdims=True)
    P = np.divide(F, tot, out=np.zeros_like(F), where=tot > 0)
    pred = np.array(classes, dtype=object)[P.argmax(1)]
    conf = P.max(1)
    pred[tot[:, 0] == 0] = None
    return pred, conf, classes


def propagate(Z: np.ndarray, cell_ids: pd.Series, l2: pd.Series, cluster_labels: dict[str, str],
              cell_labels: dict[str, str], cfg) -> pd.DataFrame:
    p = cfg.propagate
    seeds = l2.map(cluster_labels)
    direct = cell_ids.map(cell_labels)
    seeds = direct.combine_first(seeds)
    pred, conf, _ = label_spreading(Z, seeds, p.knn, p.alpha)
    out = pd.DataFrame({"cell_id": cell_ids.values, "label": pred, "confidence": conf,
                        "source": np.where(direct.notna(), "cell_review",
                                           np.where(l2.map(cluster_labels).notna(), "cluster_review", "propagated"))})
    out.loc[(out.source == "propagated") & (out.confidence < p.min_confidence), "label"] = None
    return out


def label_issues(Z: np.ndarray, labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices of likely mislabelled reviewed cells (Cleanlab confident learning, out-of-fold LR probs)."""
    from cleanlab.filter import find_label_issues
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    classes, yi = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        return np.zeros(0, dtype=int)
    probs = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), Z, yi,
                              cv=min(5, np.bincount(yi).min()), method="predict_proba")
    return np.flatnonzero(find_label_issues(yi, probs, return_indices_ranked_by=None))
