"""Offline benchmark of the active-learning queue against an oracle (``cytocluster al-sim``).

The oracle is either expert proxy labels (``labels/proxy.parquet``) or the L1/L2 cluster ids as stand-in
phenotypes. Splits are grouped by slide (labels are slide-confounded), so the probe is always scored on slides
whose cells were never in the query pool. Each strategy starts from zero labels and asks for ``batch`` cells
at a time; at every budget we record the held-out balanced accuracy / macro-F1, how many classes have at least
one label, and how many labels fell on the rare classes (the smallest classes holding <= ``rare_share`` of
the pool together).

Strategies
  random            uniform sampling (the usual baseline)
  cluster_margin    random first batch, then smallest-margin cells made diverse by k-means (Citovsky 2021)
  typiclust_margin  TypiClust until ``cold_start`` labels, then Cluster-Margin (the TCM recipe, Doucet 2023)
  hybrid            the review app's queue: TypiClust, then uncertain + rare-class + unexplored picks
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cytocluster.review.active import Probe, select_batch

STRATEGIES = ("random", "cluster_margin", "typiclust_margin", "hybrid")


def rare_classes(y: np.ndarray, share: float = 0.2) -> set:
    vc = pd.Series(y).value_counts().sort_values()
    return set(vc.index[(vc.cumsum() / vc.sum()) <= share])


def evaluate(X_tr, y_tr, X_te, y_te, C: float = 1.0) -> tuple[float, float]:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    if len(np.unique(y_tr)) < 2:
        pred = np.full(len(y_te), y_tr[0] if len(y_tr) else "", object)
    else:
        p = Probe(X_tr, y_tr, C)
        pred = p.classes[p.proba(X_te).argmax(1)]
    pred = np.asarray(pred).astype(str)
    return (float(balanced_accuracy_score(y_te, pred)),
            float(f1_score(y_te, pred, labels=np.unique(y_te), average="macro", zero_division=0)))


def run_one(X, typ, y, train, test, strategy: str, budgets, batch: int = 24, seed: int = 0, cold_start: int = 40,
            shares=(0.5, 0.25, 0.25), min_typ_pct: float = 10.0, C: float = 1.0, rare: set | None = None) -> pd.DataFrame:
    """Learning curve of one strategy on one split (``train``/``test`` are row positions into X/typ/y)."""
    Xp, tp, yp = X[train], typ[train], np.asarray(y[train]).astype(str)
    yt = np.asarray(y[test]).astype(str)
    rare = rare if rare is not None else rare_classes(yp)
    lab = np.full(len(train), None, object)
    rng = np.random.default_rng(seed)
    budgets = sorted(int(b) for b in budgets if b <= len(train))
    rows = []
    n_lab = 0
    while budgets and n_lab < budgets[-1]:
        n = min(batch, budgets[-1] - n_lab)
        free = np.flatnonzero(pd.isna(lab))
        counts = pd.Series(lab[~pd.isna(lab)]).value_counts()
        if strategy == "random" or (strategy == "cluster_margin" and (counts >= 2).sum() < 2):
            idx = rng.choice(free, min(n, len(free)), replace=False)
        elif strategy == "cluster_margin":
            idx = select_batch(Xp, tp, lab, n, seed=seed + n_lab, cold_start=0, shares=(1, 0, 0), min_typ_pct=0,
                               C=C).idx.to_numpy()
        elif strategy == "typiclust_margin":
            idx = select_batch(Xp, tp, lab, n, seed=seed + n_lab, cold_start=cold_start, shares=(1, 0, 0),
                               min_typ_pct=0, C=C).idx.to_numpy()
        elif strategy == "hybrid":
            idx = select_batch(Xp, tp, lab, n, seed=seed + n_lab, cold_start=cold_start, shares=tuple(shares),
                               min_typ_pct=min_typ_pct, C=C).idx.to_numpy()
        else:
            raise ValueError(strategy)
        if not len(idx):
            break
        lab[idx] = yp[idx]
        n_lab = int((~pd.isna(lab)).sum())
        while budgets and n_lab >= budgets[0]:
            m = ~pd.isna(lab)
            ba, f1 = evaluate(Xp[m], lab[m].astype(str), X[test], yt, C)
            got = pd.Series(lab[m]).astype(str)
            rows.append({"strategy": strategy, "seed": seed, "n": n_lab, "balanced_accuracy": ba, "macro_f1": f1,
                         "classes_found": int(got.nunique()), "rare_found": int(len(set(got) & rare)),
                         "rare_labels": int(got.isin(rare).sum())})
            budgets.pop(0)
    return pd.DataFrame(rows)


def simulate(X, typ, y, groups, budgets, strategies=STRATEGIES, seeds=(0, 1, 2), folds: int = 3, batch: int = 24,
             cold_start: int = 40, shares=(0.5, 0.25, 0.25), min_typ_pct: float = 10.0, C: float = 1.0,
             rare_share: float = 0.2, n_jobs: int = 1) -> pd.DataFrame:
    """All strategies x seeds x slide-grouped folds; one row per (strategy, seed, fold, budget)."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold

    y = np.asarray(y).astype(str)
    splits = list(GroupKFold(n_splits=folds).split(X, y, groups))
    rare = [rare_classes(y[tr], rare_share) for tr, _ in splits]

    def job(s, seed, f):
        tr, te = splits[f]
        out = run_one(X, typ, y, tr, te, s, budgets, batch, seed, cold_start, shares, min_typ_pct, C, rare[f])
        return out.assign(fold=f, n_rare_classes=len(rare[f]), n_classes=len(np.unique(y[tr])))

    def ceiling(f):
        tr, te = splits[f]
        ba, f1 = evaluate(X[tr], y[tr], X[te], y[te], C)
        got = pd.Series(y[tr])
        return pd.DataFrame([{"strategy": "all_labels", "seed": 0, "n": len(tr), "balanced_accuracy": ba,
                              "macro_f1": f1, "classes_found": int(got.nunique()),
                              "rare_found": int(len(set(got) & rare[f])), "rare_labels": int(got.isin(rare[f]).sum()),
                              "fold": f, "n_rare_classes": len(rare[f]), "n_classes": int(got.nunique())}])

    res = Parallel(n_jobs=n_jobs)([delayed(job)(s, seed, f) for s in strategies for seed in seeds for f in range(folds)]
                                  + [delayed(ceiling)(f) for f in range(folds)])
    return pd.concat(res, ignore_index=True)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    """Mean (and std over seed x fold) per strategy and budget."""
    m = ["balanced_accuracy", "macro_f1", "classes_found", "rare_found", "rare_labels"]
    g = res.assign(n=res.n.where(res.strategy != "all_labels", int(res.n[res.strategy == "all_labels"].mean()))
                   if (res.strategy == "all_labels").any() else res.n).groupby(["strategy", "n"])
    out = g[m].mean().round(3)
    out["bal_acc_sd"] = g["balanced_accuracy"].std().round(3)
    return out.reset_index()
