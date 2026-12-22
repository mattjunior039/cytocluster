"""Labels for every cell from the review decisions, at cohort scale (tens of millions of cells).

A class-balanced logistic regression is trained on the batch embeddings of
* individually reviewed cells (cell labels and purity "agree" votes, weighted ``cell_weight``), and
* ``per_cluster`` random cells of every accepted (or junk) cluster, labelled with the cluster label,
then streamed over all cells in chunks (the embedding matrix stays memory-mapped). Final label per cell:
the reviewer's label, else its cluster's accepted label, else the model's prediction if its probability is at
least ``min_confidence``. Cells of a labelled cluster that the model confidently puts in another class
(``suspect_p``) and reviewed labels that disagree with an out-of-fold model (Cleanlab) are listed for re-review.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from cytocluster.utils.common import load_l2norm

log = logging.getLogger(__name__)

SOURCES = ["propagated", "cluster_review", "cell_review"]


def _codes(values: np.ndarray, names: list[str]) -> np.ndarray:
    lut = {n: i for i, n in enumerate(names)}
    return np.array([lut[v] for v in values], dtype=np.int16)


def _composition(group: pd.Categorical, code: np.ndarray, names: list[str], key: str) -> pd.DataFrame:
    """Counts of ``code`` (``-1`` = unlabelled) within each ``group`` category."""
    g = group.codes.astype(np.int64)
    ok = g >= 0
    L = len(names) + 1
    cnt = np.bincount(g[ok] * L + (code[ok].astype(np.int64) + 1), minlength=len(group.categories) * L)
    cnt = cnt.reshape(len(group.categories), L)
    gi, li = np.nonzero(cnt)
    df = pd.DataFrame({key: np.asarray(group.categories)[gi],
                       "label": np.array([None, *names], dtype=object)[li], "n": cnt[gi, li]})
    df["frac"] = df.n / df.groupby(key).n.transform("sum")
    return df.sort_values([key, "n"], ascending=[True, False]).reset_index(drop=True)


def label_all_cells(Z: np.ndarray, meta: pd.DataFrame, l2_labels: dict, cell_labels: dict, *, per_cluster: int = 200,
                    cell_weight: float = 5.0, C: float = 1.0, min_confidence: float = 0.6, suspect_p: float = 0.9,
                    check_per_slide: int = 20, chunk: int = 1_000_000, seed: int = 0):
    """``Z`` (n, d) row-aligned with ``meta`` (cell_id, slide_uid, l2); ``l2_labels`` {l2: label} (inheritance from
    L1 already applied); ``cell_labels`` {cell_id: label}. Returns (per-cell labels, tables, summary)."""
    from sklearn.linear_model import LogisticRegression

    from cytocluster.propagate.labels import label_issues
    from cytocluster.review.active import probe_cv

    t0 = time.time()
    n = len(meta)
    if Z.shape[0] != n:
        raise ValueError(f"embeddings ({Z.shape[0]}) and cells ({n}) are not aligned")
    rng = np.random.default_rng(seed)
    l2 = pd.Categorical(meta.l2.astype(str))
    slide = pd.Categorical(meta.slide_uid.astype(str))
    cl_of_l2 = np.array([l2_labels.get(c) for c in l2.categories], dtype=object)
    cl_lab = cl_of_l2[l2.codes] if len(cl_of_l2) else np.full(n, None, object)
    has_cl = pd.notna(cl_lab)

    direct = pd.Series(cell_labels, dtype=object)
    direct = direct[direct.notna() & (direct.astype(str) != "")]
    drow = pd.Index(meta.cell_id.astype(str)).get_indexer(direct.index.astype(str))
    dlab = direct.to_numpy()[drow >= 0].astype(str)
    drow = drow[drow >= 0]

    cand = np.setdiff1d(np.flatnonzero(has_cl), drow)
    crow = np.zeros(0, np.int64)
    if len(cand):
        g = pd.DataFrame({"row": cand, "g": l2.codes[cand], "k": rng.random(len(cand))})
        crow = np.sort(g.sort_values("k").groupby("g", sort=False).head(per_cluster).row.to_numpy())
    rows = np.concatenate([drow, crow]).astype(np.int64)
    y = np.concatenate([dlab, cl_lab[crow].astype(str)])
    w = np.concatenate([np.full(len(drow), cell_weight), np.ones(len(crow))])
    order = np.argsort(rows)
    X = np.empty((len(rows), Z.shape[1]), np.float32)
    X[order] = load_l2norm(Z[rows[order]])
    log.info("training set: %d reviewed cells + %d cluster samples (%.0fs)", len(drow), len(crow), time.time() - t0)

    names = sorted(set(y) | {str(v) for v in cl_of_l2 if v is not None})
    classes = np.unique(y)
    model = None
    if len(classes) >= 2:
        model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(
            X, np.searchsorted(classes, y), sample_weight=w)
    cv = probe_cv(X[: len(drow)], dlab, C, seed) if len(drow) else None
    issues = np.zeros(0, int)
    if len(drow) > 50:
        try:
            issues = drow[label_issues(X[: len(drow)], dlab, seed)]
        except ImportError:
            log.warning("cleanlab not installed: skipping label-issue detection")

    final = np.full(n, -1, np.int16)
    final[has_cl] = _codes(cl_lab[has_cl].astype(str), names)
    final[drow] = _codes(dlab, names)
    source = np.zeros(n, np.int8)
    source[has_cl] = 1
    source[drow] = 2
    conf = np.full(n, np.nan, np.float32)
    mcode = np.full(n, -1, np.int16)
    mconf = np.full(n, np.nan, np.float32)
    if model is not None:
        to_name = _codes(classes, names)
        col_of = np.full(len(names), -1, np.int64)
        col_of[to_name] = np.arange(len(classes))
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            P = model.predict_proba(load_l2norm(Z[s:e]))
            am = P.argmax(1)
            mcode[s:e], mconf[s:e] = to_name[am], P[np.arange(e - s), am]
            f = final[s:e]
            new = (f < 0) & (mconf[s:e] >= min_confidence)
            f[new] = mcode[s:e][new]
            col = np.where(f >= 0, col_of[np.maximum(f, 0)], -1)
            ok = col >= 0
            conf[s:e][ok] = P[np.flatnonzero(ok), col[ok]]
            if (s // chunk) % 10 == 0:
                log.info("predicted %d / %d cells (%.0fs)", e, n, time.time() - t0)
    suspect = (source == 1) & (mcode >= 0) & (mcode != final) & (mconf >= suspect_p)
    issue = np.zeros(n, bool)
    issue[issues] = True

    cat = lambda c: pd.Categorical.from_codes(c, names) if names else pd.Categorical([None] * n)  # noqa: E731
    out = pd.DataFrame({"cell_id": meta.cell_id.to_numpy(), "label": cat(final), "confidence": conf,
                        "source": pd.Categorical.from_codes(source, SOURCES), "model_label": cat(mcode),
                        "model_confidence": mconf, "suspect": suspect, "label_issue": issue})

    chk = []
    for why, mask in (("reviewed label disagrees with the model", issue),
                      ("model disagrees with the cluster label", suspect)):
        idx = np.flatnonzero(mask)
        if len(idx):
            d = pd.DataFrame({"row": idx, "slide_uid": np.asarray(slide)[idx], "conf": mconf[idx]})
            d = d.sort_values("conf", ascending=False).groupby("slide_uid", sort=False).head(check_per_slide)
            chk.append(d.assign(why=why))
    check = pd.DataFrame(columns=["cell_id", "slide_uid", "l2", "label", "model_label", "model_confidence", "why"])
    if chk:
        r = pd.concat(chk).drop_duplicates("row")
        rr = r.row.to_numpy()
        check = pd.DataFrame({"cell_id": out.cell_id.to_numpy()[rr], "slide_uid": r.slide_uid.to_numpy(),
                              "l2": np.asarray(l2)[rr], "label": np.asarray(out.label)[rr],
                              "model_label": np.asarray(out.model_label)[rr], "model_confidence": mconf[rr],
                              "why": r.why.to_numpy()})
    tables = {"slide_labels": _composition(slide, final, names, "slide_uid"),
              "cluster_model": _composition(l2, mcode, names, "l2") if model is not None else pd.DataFrame(
                  columns=["l2", "label", "n", "frac"]),
              "check": check}
    vc = out.label.value_counts()
    summary = {"n_cells": int(n), "n_reviewed_cells": int(len(drow)), "n_cluster_samples": int(len(crow)),
               "n_labelled_clusters": int(sum(v is not None for v in cl_of_l2)), "classes": [str(c) for c in classes],
               "model": model is not None, "labelled_frac": float((final >= 0).mean()) if n else 0.0,
               "by_source": {s: int((source == i).sum()) for i, s in enumerate(SOURCES)},
               "label_counts": {str(k): int(v) for k, v in vc[vc > 0].items()},
               "cv_reviewed_cells": cv, "n_suspect": int(suspect.sum()), "n_label_issues": int(issue.sum()),
               "n_check": int(len(check)), "seconds": round(time.time() - t0, 1)}
    return out, tables, summary
