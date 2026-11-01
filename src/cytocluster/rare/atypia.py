"""Weakly supervised atypia score: a linear probe on the frozen pipeline embeddings.

Unsupervised outlier scores (``rare.score``) find *uncommon* cells, but abnormal squamous cells are not uncommon
on a positive slide and form their own clusters, so they score as typical. The few pathologist annotations that
already exist (cx_20260513 geojson: benign / ASC-US+LSIL / ASC-H+HSIL), optionally plus public datasets, train a
4-class logistic probe whose extra ``background`` class is a random sample of detected objects (overwhelmingly
RBCs, leukocytes and normal cells), so non-epithelial objects are not forced into a squamous class.

``atypia_raw = P(lsil) + P(hsil)``. A separate cell gate (annotated cell vs random detected object) suppresses
blood, leukocytes and debris: ``atypia_score = atypia_raw * min(1, p_cell / t)``, where ``t`` keeps ``gate_keep`` of
the out-of-fold abnormal annotated cells. A plain ``atypia_raw * p_cell`` under-ranked HSIL (small, dark cells look
background-like to the gate). It ranks cells for review; it is not a diagnosis.

Validation is leave-one-slide-out. Because labels are strongly confounded with slide (some slides are nearly all
HSIL, others all benign), the headline metric is the *within-slide* AUROC (abnormal vs benign, averaged over
held-out slides that have both), which cannot be won by recognising slides.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CLASSES = ["background", "benign", "lsil", "hsil"]
GEOJSON_MAP = {"benign_unspecified": "benign", "asc_us_lsil": "lsil", "asc_h_hsil": "hsil"}
PUBLIC_MAP = {
    "herlev": {"normal_superficial": "benign", "normal_intermediate": "benign", "normal_columnar": "benign",
               "light_dysplastic": "lsil", "moderate_dysplastic": "hsil", "severe_dysplastic": "hsil",
               "carcinoma_in_situ": "hsil"},
    "sipakmed": {"superficial_intermediate": "benign", "parabasal": "benign", "metaplastic": "benign",
                 "koilocytotic": "lsil", "dyskeratotic": "lsil"},
    "riva": {"nilm": "benign", "ascus": "lsil", "lsil": "lsil", "asch": "hsil", "hsil": "hsil", "scc": "hsil"},
}


def _probe(C: float, X: np.ndarray, n_pcs: int = 256):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    k = int(min(n_pcs, X.shape[1], len(X) - 1))
    return make_pipeline(StandardScaler(), PCA(k, random_state=0),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def atypia_from_proba(P: np.ndarray, classes) -> np.ndarray:
    cl = list(classes)
    return sum(P[:, cl.index(c)] for c in ("lsil", "hsil") if c in cl)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def within_slide_auc(y: np.ndarray, s: np.ndarray, groups: np.ndarray, min_per_class: int = 5) -> tuple[float, int]:
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if y[m].sum() >= min_per_class and (1 - y[m]).sum() >= min_per_class:
            vals.append(_auc(y[m], s[m]))
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


def loso_eval(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float,
              extra: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[dict, np.ndarray]:
    """Leave-one-slide-out over the labelled cells (benign/lsil/hsil). ``extra`` (X, y) is always in the training
    folds (public cells). Returns metrics and out-of-fold P(lsil)+P(hsil)."""
    oof = np.full(len(y), np.nan)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        Xtr, ytr = X[tr], y[tr]
        if extra is not None:
            Xtr, ytr = np.vstack([Xtr, extra[0]]), np.concatenate([ytr, extra[1]])
        m = _probe(C, Xtr).fit(Xtr, ytr)
        oof[te] = atypia_from_proba(m.predict_proba(X[te]), m.classes_)
    abn = (y != "benign").astype(int)
    hs = y != "lsil"
    w, n = within_slide_auc(abn, oof, groups)
    wh, nh = within_slide_auc(abn[hs], oof[hs], groups[hs])
    return {"C": C, "auc_within": w, "n_slides": n, "auc_within_hsil": wh, "n_slides_hsil": nh,
            "auc_pooled": _auc(abn, oof), "auc_pooled_hsil": _auc(abn[hs], oof[hs])}, oof


class AtypiaModel:
    """``head``: benign/lsil/hsil probe on annotated cells (+ public). ``gate``: annotated-cell-like vs random detected
    object (blood, leukocytes, debris), so those cannot reach the top of the ranking.
    ``atypia_score = (P(lsil) + P(hsil)) * min(1, P(cell-like) / gate_thr)``; without ``gate_thr`` (older models) the
    gate multiplies directly."""

    def __init__(self, head, gate, gate_thr: float | None = None):
        self.head, self.gate, self.gate_thr = head, gate, gate_thr

    def score(self, X: np.ndarray) -> pd.DataFrame:
        P = self.head.predict_proba(X)
        out = pd.DataFrame({f"p_{c}": P[:, i] for i, c in enumerate(self.head.classes_)})
        out["atypia_raw"] = atypia_from_proba(P, self.head.classes_)
        out["p_cell"] = self.gate.predict_proba(X)[:, list(self.gate.classes_).index(1)] if self.gate else 1.0
        thr = getattr(self, "gate_thr", None)
        w = np.clip(out.p_cell / thr, 0.0, 1.0) if thr else out.p_cell
        out["atypia_score"] = out.atypia_raw * w
        return out


def fit_gate(X_lab: np.ndarray, X_bg: np.ndarray, groups: np.ndarray, C: float = 0.1,
             abnormal: np.ndarray | None = None, keep: float = 0.95):
    """Annotated (any class) vs random detected objects. Returns (gate, CV AUROC, threshold): the threshold keeps
    ``keep`` of the out-of-fold annotated cells (the ``abnormal`` ones if given), grouped by slide."""
    X = np.vstack([X_lab, X_bg])
    y = np.r_[np.ones(len(X_lab), int), np.zeros(len(X_bg), int)]
    aucs = []
    oof = np.full(len(X_lab), np.nan)
    rng = np.random.default_rng(0)
    bg_fold = rng.integers(0, 5, len(X_bg))
    for k in range(5):  # background has no slide grouping that matches the labels; plain 5-fold for both
        lab_te = np.isin(groups, np.unique(groups)[k::5])
        te = np.r_[lab_te, bg_fold == k]
        if lab_te.any():
            m = _probe(C, X[~te], n_pcs=64).fit(X[~te], y[~te])
            p = m.predict_proba(X[te])[:, 1]
            aucs.append(_auc(y[te], p))
            oof[lab_te] = p[: lab_te.sum()]
    gate = _probe(C, X, n_pcs=64).fit(X, y)
    ref = oof[abnormal] if abnormal is not None and abnormal.any() else oof
    thr = float(np.nanquantile(ref, 1 - keep)) if np.isfinite(ref).any() else None
    return gate, float(np.nanmean(aucs)) if aucs else np.nan, thr


def fit_atypia(X_lab: np.ndarray, y_lab: np.ndarray, groups: np.ndarray, X_bg: np.ndarray | None = None,
               X_pub: np.ndarray | None = None, y_pub: np.ndarray | None = None, C_grid=(0.001, 0.01, 0.1),
               gate_keep: float = 0.95):
    """Select C (and whether public data helps) by within-slide LOSO AUROC, refit the head on everything and fit
    the cell gate on annotated vs ``X_bg``. Returns (AtypiaModel, metrics DataFrame, out-of-fold head scores)."""
    options = {"inhouse": None}
    if X_pub is not None and len(X_pub):
        options["inhouse+public"] = (X_pub, y_pub)
    rows, oofs = [], {}
    for name, extra in options.items():
        for C in C_grid:
            m, oof = loso_eval(X_lab, y_lab, groups, C, extra)
            rows.append({"train": name, **m})
            oofs[(name, C)] = oof
            log.info("atypia LOSO %s C=%g: within-slide AUROC %.3f (%d slides), HSIL %.3f, pooled %.3f",
                     name, C, m["auc_within"], m["n_slides"], m["auc_within_hsil"], m["auc_pooled"])
    res = pd.DataFrame(rows)
    best = res.sort_values(["auc_within", "auc_pooled"], ascending=False).iloc[0]
    res["selected"] = (res.train == best.train) & (res.C == best.C)
    extra = options[best.train]
    Xh, yh = (X_lab, y_lab) if extra is None else (np.vstack([X_lab, extra[0]]), np.concatenate([y_lab, extra[1]]))
    head = _probe(float(best.C), Xh).fit(Xh, yh)
    gate, thr = None, None
    if X_bg is not None and len(X_bg):
        gate, gate_auc, thr = fit_gate(X_lab, X_bg, groups, abnormal=y_lab != "benign", keep=gate_keep)
        res["gate_auc"], res["gate_thr"] = gate_auc, thr
        log.info("cell gate (annotated vs random objects) CV AUROC %.3f, threshold %.3f", gate_auc, thr)
    return AtypiaModel(head, gate, thr), res, oofs[(best.train, best.C)]


def score_cells(model: AtypiaModel, X: np.ndarray, chunk: int = 200_000) -> pd.DataFrame:
    return pd.concat([model.score(X[s: s + chunk]) for s in range(0, len(X), chunk)], ignore_index=True)
