"""Unbiased accuracy of the propagated (all-cell) labels on the blind held-out set: uniformly random cells labelled
in the review app's Held-out tab, which never train the queue or propagation."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

NOT_A_CLASS = {"unsure", "skip"}


def evaluate_heldout(truth: pd.DataFrame, pred: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """``truth``: cell_id, reviewer, label (latest blind label per reviewer). ``pred``: cell_id, label (propagated;
    null = model abstained), optional confidence. Returns (summary, per-class table, cell table).

    Per reviewer: coverage (share of labelled cells given a propagated label), accuracy and balanced accuracy on the
    covered cells, and accuracy with abstentions counted as wrong. With two or more reviewers, pairwise Cohen's
    kappa on the cells both labelled (inter-observer agreement: the ceiling for any model)."""
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

    t = truth[~truth.label.isin(NOT_A_CLASS) & truth.label.notna()].copy()
    p = pred.rename(columns={"label": "pred", "confidence": "pred_confidence"})
    cells = t.merge(p, on="cell_id", how="left")
    summary: dict = {"reviewers": {}, "n_unsure": int(truth.label.isin(NOT_A_CLASS).sum())}
    rows = []
    for rv, g in cells.groupby("reviewer"):
        cov = g.pred.notna()
        ok = (g.pred == g.label) & cov
        c = g[cov]
        summary["reviewers"][rv] = {
            "n": int(len(g)), "coverage": float(cov.mean()) if len(g) else None,
            "accuracy_covered": float(ok[cov].mean()) if cov.any() else None,
            "balanced_accuracy_covered": float(balanced_accuracy_score(c.label, c.pred)) if len(c) else None,
            "accuracy_all": float(ok.mean()) if len(g) else None}
        for lab, h in g.groupby("label"):
            hc = h.pred.notna()
            rows.append({"reviewer": rv, "label": lab, "n": int(len(h)), "abstained": int((~hc).sum()),
                         "recall": float((h.pred == lab).mean()),
                         "top_confusion": h.pred[hc & (h.pred != lab)].value_counts().index[0]
                         if (hc & (h.pred != lab)).any() else None})
    kap = {}
    for a, b in combinations(sorted(cells.reviewer.unique()), 2):
        m = cells[cells.reviewer == a][["cell_id", "label"]].merge(cells[cells.reviewer == b][["cell_id", "label"]],
                                                                   on="cell_id")
        if len(m) >= 2:
            kap[f"{a}|{b}"] = {"n": int(len(m)), "agreement": float((m.label_x == m.label_y).mean()),
                               "kappa": float(cohen_kappa_score(m.label_x, m.label_y))
                               if m.label_x.nunique() + m.label_y.nunique() > 2 else np.nan}
    if kap:
        summary["inter_reviewer"] = kap
    per_class = pd.DataFrame(rows, columns=["reviewer", "label", "n", "abstained", "recall", "top_confusion"])
    return summary, per_class, cells
