"""Batch-effect handling (slide / scan-date) in a PCA space.

Methods: none | center (per-batch mean removal) | harmony. ``auto`` picks the method with the best trade-off
between batch mixing (slide-leakage ratio, lower better) and label preservation (kNN bAcc on any proxy labels).
Harmony is transductive, so it is fitted on the clustering subsample and extended to all cells by averaging
the correction offsets of each cell's nearest same-batch subsample neighbours.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field

import numpy as np

from cytocluster.utils.common import l2norm

log = logging.getLogger(__name__)


@dataclass
class BatchModel:
    method: str
    pca_mean: np.ndarray
    pca_components: np.ndarray
    batch_means: dict = field(default_factory=dict)
    ref_Z: np.ndarray | None = None          # harmony: subsample PCA coords
    ref_offsets: np.ndarray | None = None    # harmony: corrected - uncorrected
    ref_batches: np.ndarray | None = None
    k: int = 10

    def project(self, X: np.ndarray) -> np.ndarray:
        return (l2norm(X.astype(np.float32)) - self.pca_mean) @ self.pca_components.T

    def transform(self, X: np.ndarray, batches: np.ndarray) -> np.ndarray:
        Z = self.project(X)
        if self.method == "none":
            return Z
        if self.method == "center":
            out = Z.copy()
            for b in np.unique(batches):
                if b in self.batch_means:
                    out[batches == b] -= self.batch_means[b]
                else:
                    out[batches == b] -= Z[batches == b].mean(0)
            return out
        if self.method == "harmony":
            return Z + self._ingest_offsets(Z, batches)
        raise ValueError(self.method)

    def _ingest_offsets(self, Z: np.ndarray, batches: np.ndarray) -> np.ndarray:
        from sklearn.neighbors import NearestNeighbors

        off = np.zeros_like(Z)
        for b in np.unique(batches):
            q = batches == b
            ref = self.ref_batches == b
            if ref.sum() < self.k:
                ref = np.ones(len(self.ref_Z), bool)
            nn = NearestNeighbors(n_neighbors=min(self.k, ref.sum())).fit(self.ref_Z[ref])
            _, idx = nn.kneighbors(Z[q])
            off[q] = self.ref_offsets[ref][idx].mean(1)
        return off

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> BatchModel:
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_pca(X: np.ndarray, dim: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.decomposition import PCA

    Xn = l2norm(X.astype(np.float32))
    p = PCA(min(dim, Xn.shape[1], len(Xn)), random_state=seed, svd_solver="randomized").fit(Xn)
    return p.mean_.astype(np.float32), p.components_.astype(np.float32)


def fit_batch_model(X: np.ndarray, batches: np.ndarray, method: str, dim: int = 128, seed: int = 0) -> BatchModel:
    mean, comp = fit_pca(X, dim, seed)
    bm = BatchModel(method, mean, comp)
    Z = bm.project(X)
    if method == "center":
        bm.batch_means = {b: Z[batches == b].mean(0) for b in np.unique(batches)}
    elif method == "harmony":
        import harmonypy
        import pandas as pd

        ho = harmonypy.run_harmony(Z, pd.DataFrame({"b": batches.astype(str)}), ["b"], random_state=seed)
        Zc = np.asarray(ho.Z_corr)
        if Zc.shape[0] != Z.shape[0]:
            Zc = Zc.T
        bm.ref_Z, bm.ref_offsets, bm.ref_batches = Z, (Zc - Z).astype(np.float32), batches
    return bm


def choose_method(X: np.ndarray, batches: np.ndarray, labels: np.ndarray | None, dim: int, seed: int = 0,
                  candidates=("none", "center", "harmony"), max_label_drop: float = 0.02) -> tuple[str, list[dict]]:
    """Pick the method that minimises slide leakage subject to <= ``max_label_drop`` loss in label kNN bAcc."""
    from cytocluster.eval.probe import knn_eval, slide_leakage

    rows = []
    for m in candidates:
        try:
            bm = fit_batch_model(X, batches, m, dim, seed)
        except ImportError as e:
            log.warning("batch method %s unavailable: %s", m, e)
            continue
        Z = bm.transform(X, batches)
        r = {"method": m, **slide_leakage(Z, batches)}
        if labels is not None:
            lm = labels != None  # noqa: E711
            lm &= labels.astype(str) != "nan"
            if lm.sum() > 50:
                r.update(knn_eval(Z[lm], labels[lm].astype(str), batches[lm], ks=(20,)))
        rows.append(r)
        log.info("batch method %s: %s", m, r)
    base = next((r for r in rows if r["method"] == "none"), rows[0])
    ok = [r for r in rows if "knn20_bacc" not in base or r.get("knn20_bacc", 0) >= base["knn20_bacc"] - max_label_drop]
    best = min(ok, key=lambda r: r["slide_leakage"])
    return best["method"], rows
