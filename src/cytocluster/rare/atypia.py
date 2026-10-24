"""Weakly supervised atypia score: a linear probe on the frozen pipeline embeddings.

Unsupervised outlier scores (``rare.score``) find *uncommon* cells, but abnormal squamous cells are not uncommon
on a positive slide and form their own clusters, so they score as typical. The few pathologist annotations that
already exist (cx_20260513 geojson: benign / ASC-US+LSIL / ASC-H+HSIL), optionally plus public datasets, train a
4-class logistic probe whose extra ``background`` class is a random sample of detected objects (overwhelmingly
RBCs, leukocytes and normal cells), so non-epithelial objects are not forced into a squamous class.

``atypia_score = P(lsil) + P(hsil)``. It ranks cells for review; it is not a diagnosis.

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
    """Leave-one-slide-out over the labelled cells (``y`` in CLASSES minus background). ``extra`` (X, y) is
    always in the training folds (public cells, background sample). Returns metrics and out-of-fold scores."""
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


def fit_atypia(X_lab: np.ndarray, y_lab: np.ndarray, groups: np.ndarray, X_bg: np.ndarray,
               X_pub: np.ndarray | None = None, y_pub: np.ndarray | None = None, C_grid=(0.01, 0.1, 1.0)):
    """Select C (and whether public data helps) by within-slide LOSO AUROC, then refit on everything.
    Returns (fitted probe, metrics DataFrame, out-of-fold scores of the selected setting)."""
    bg = (X_bg, np.full(len(X_bg), "background", dtype=object))
    options = {"inhouse": bg}
    if X_pub is not None and len(X_pub):
        options["inhouse+public"] = (np.vstack([X_bg, X_pub]), np.concatenate([bg[1], y_pub]))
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
    Xall = np.vstack([X_lab, extra[0]])
    model = _probe(float(best.C), Xall).fit(Xall, np.concatenate([y_lab, extra[1]]))
    return model, res, oofs[(best.train, best.C)]


def score_cells(model, X: np.ndarray, chunk: int = 200_000) -> pd.DataFrame:
    parts = [model.predict_proba(X[s: s + chunk]) for s in range(0, len(X), chunk)]
    P = np.concatenate(parts) if parts else np.zeros((0, len(model.classes_)))
    out = pd.DataFrame({f"p_{c}": P[:, i] for i, c in enumerate(model.classes_)})
    out["atypia_score"] = atypia_from_proba(P, model.classes_)
    return out
