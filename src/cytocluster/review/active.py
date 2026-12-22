"""Active learning for individual-cell labels: which unlabelled cells the reviewer should label next.

Feature space: the batch-corrected foundation-model embedding (L2-normalised) concatenated with a down-weighted
block of robust-standardised morphometrics (size, N:C ratio, chromatin, ...). The queue is therefore
morphology-aware even where the embedding is not, and the probe can use both.

Strategy (budget-aware hybrid):
  * Cold start (few labels): TypiClust (Hacohen et al., ICML 2022). k-means the pool into |L|+B clusters and
    take the most typical (densest) cell of each of the largest clusters that hold no labelled cell. At low
    budgets typical cells teach more than uncertain ones.
  * Afterwards (as in TCM, Doucet et al. 2023) each batch mixes three kinds of pick:
      - uncertain: smallest margin p1-p2 of a class-balanced logistic probe, made diverse with Cluster-Margin
        (Citovsky et al., NeurIPS 2021): k-means the ~10xB least certain cells, take the least certain per group;
      - rare-class ("maybe X"): highest predicted probability for the least-labelled classes (artifacts excluded), so that
        abnormal and rare classes accumulate examples quickly (targeted selection, cf. SIMILAR, Kothawade et al.
        NeurIPS 2021);
      - unexplored: greedy k-center (Sener & Savarese, ICLR 2018) over typical-enough cells, farthest from every
        labelled or chosen cell, to surface phenotypes nobody has labelled yet.
    Cells in the sparsest ``min_typ_pct`` % of the pool (isolated debris, scanner junk) are not used for the
    uncertain and unexplored picks.
  * Non-diagnostic material is never queued (``Queue``): pool cells of clusters the reviewer marked as junk or
    labelled with a ``skip_labels`` class (RBC, debris/artifact), cells within cosine ``artifact_hide_sim`` of
    any cell labelled with such a class, and, once the probe knows those classes, cells it puts there with
    P >= ``artifact_hide_p``. Triage clusters first; the queue then spends labels on real cell phenotypes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cytocluster.utils.common import l2norm

ARTIFACT = "debris_artifact"
SKIP_LABELS = (ARTIFACT, "rbc")  # non-diagnostic classes: labelled, but their look-alikes are not queued
NOT_TRAINING = {"unsure", "skip"}  # answered (never re-queued) but not a class


def morph_block(m: pd.DataFrame | np.ndarray | None, weight: float) -> np.ndarray | None:
    """Robust z-scores (median/IQR, clipped to +-5, NaN -> 0), scaled so the block's norm is ~``weight`` x the
    unit-norm embedding's."""
    if m is None or weight <= 0:
        return None
    v = np.asarray(m, dtype=np.float64)
    if v.ndim != 2 or not v.shape[1]:
        return None
    with np.errstate(all="ignore"):
        med = np.nanmedian(v, 0)
        iqr = np.nanpercentile(v, 75, 0) - np.nanpercentile(v, 25, 0)
    med = np.where(np.isfinite(med), med, 0)
    iqr = np.where(np.isfinite(iqr) & (iqr > 0), iqr, 1)
    z = np.clip((v - med) / iqr, -5, 5)
    z[~np.isfinite(z)] = 0
    return (z * weight / np.sqrt(v.shape[1])).astype(np.float32)


def pool_features(Z: np.ndarray, morph: pd.DataFrame | np.ndarray | None = None, morph_weight: float = 0.5) -> np.ndarray:
    """[L2-normalised embedding | weighted morphometric z-scores]; the first ``Z.shape[1]`` columns stay unit-norm."""
    Zn = l2norm(np.asarray(Z, np.float32))
    mb = morph_block(morph, morph_weight)
    return Zn if mb is None else np.hstack([Zn, mb]).astype(np.float32)


def typicality(X: np.ndarray, k: int = 20) -> np.ndarray:
    """Mean cosine similarity to the k nearest neighbours: high = dense, typical; low = isolated."""
    from cytocluster.cluster.graph import knn

    _, sim = knn(X, min(k, len(X) - 1))
    return sim.mean(1).astype(np.float32)


def sample_pool(groups: np.ndarray, size: int, must: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """Sorted row positions: every ``must`` row, then half the rest spread evenly over ``groups`` (e.g. L2 clusters,
    so small phenotypes are represented) and half uniformly at random."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    must = np.unique(np.asarray(must if must is not None else [], np.int64))
    if size >= n:
        return np.arange(n)
    taken = np.zeros(n, bool)
    taken[must] = True
    rest = max(0, size - int(taken.sum()))
    codes, uniq = pd.factorize(pd.Series(groups), sort=True)
    q = (rest // 2) // max(1, len(uniq))
    if q:
        order = rng.permutation(n)
        o = order[~taken[order]]
        rank = pd.Series(codes[o]).groupby(codes[o]).cumcount().to_numpy()
        taken[o[rank < q]] = True
    left = np.flatnonzero(~taken)
    extra = max(0, size - int(taken.sum()))
    taken[rng.choice(left, min(extra, len(left)), replace=False)] = True
    return np.flatnonzero(taken)


class Probe:
    """Class-balanced multinomial logistic regression on pool features."""

    def __init__(self, X: np.ndarray, y: np.ndarray, C: float = 1.0):
        from sklearn.linear_model import LogisticRegression

        self.classes, yi = np.unique(np.asarray(y, object).astype(str), return_inverse=True)
        self.model = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, yi)

    def proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


def probe_cv(X: np.ndarray, y: np.ndarray, C: float = 1.0, seed: int = 0) -> dict | None:
    """Stratified CV balanced accuracy of the probe over classes with >= 3 labels (None if < 2 such classes)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    y = np.asarray(y, object).astype(str)
    vc = pd.Series(y).value_counts()
    keep = np.isin(y, vc[vc >= 3].index)
    if (vc >= 3).sum() < 2:
        return None
    Xk, yk = X[keep], y[keep]
    k = int(min(5, pd.Series(yk).value_counts().min()))
    pred = cross_val_predict(LogisticRegression(C=C, max_iter=2000, class_weight="balanced"), Xk, yk,
                             cv=StratifiedKFold(k, shuffle=True, random_state=seed))
    return {"balanced_accuracy": float(balanced_accuracy_score(yk, pred)), "n": int(len(yk)), "folds": k,
            "classes": int(len(np.unique(yk)))}


def _kmeans_labels(X: np.ndarray, k: int, seed: int, max_fit: int = 50_000) -> np.ndarray:
    from sklearn.cluster import KMeans, MiniBatchKMeans

    k = max(1, min(k, len(X)))
    if len(X) <= 5000:
        return KMeans(k, n_init=1, random_state=seed).fit_predict(X)
    rng = np.random.default_rng(seed)
    fit = X[rng.choice(len(X), min(max_fit, len(X)), replace=False)]
    km = MiniBatchKMeans(k, n_init=1, random_state=seed, batch_size=4096).fit(fit)
    return km.predict(X)


def _diverse_pick(X: np.ndarray, score: np.ndarray, k: int, seed: int) -> np.ndarray:
    """``k`` rows: k-means into k groups and keep the highest-scoring row of each (best first)."""
    if k <= 0 or not len(X):
        return np.zeros(0, np.int64)
    if len(X) <= k:
        return np.argsort(-score, kind="stable")
    lab = _kmeans_labels(X, k, seed)
    best = pd.DataFrame({"g": lab, "s": score}).groupby("g").s.idxmax().to_numpy()
    return best[np.argsort(-score[best], kind="stable")][:k]


def typiclust(X: np.ndarray, typ: np.ndarray, labelled: np.ndarray, avail: np.ndarray, n: int, seed: int = 0,
              max_clusters: int = 1000) -> np.ndarray:
    """TypiClust: most typical available cell of each of the largest clusters without a labelled cell."""
    k = int(min(max_clusters, labelled.sum() + n, max(1, len(X) // 5)))
    lab = _kmeans_labels(X, max(k, 1), seed)
    covered = set(lab[labelled])
    sizes = np.bincount(lab, minlength=lab.max() + 1)
    order = sorted(range(len(sizes)), key=lambda c: (c in covered, -sizes[c]))
    picks: list[int] = []
    used = np.zeros(len(X), bool)
    while len(picks) < n:
        before = len(picks)
        for c in order:
            m = np.flatnonzero((lab == c) & avail & ~used)
            if len(m):
                j = int(m[np.argmax(typ[m])])
                picks.append(j)
                used[j] = True
                if len(picks) >= n:
                    break
        if len(picks) == before:
            break
    return np.asarray(picks, np.int64)


def _kcenter(Xc: np.ndarray, centers: np.ndarray, k: int) -> np.ndarray:
    """Greedy k-center on cosine distance: rows of ``Xc`` farthest from ``centers`` and from each other."""
    if k <= 0 or not len(Xc):
        return np.zeros(0, np.int64)
    Xn = l2norm(Xc)
    if len(centers):
        Cn = l2norm(centers)
        mind = np.full(len(Xn), np.inf)
        for s in range(0, len(Cn), 2048):
            mind = np.minimum(mind, 1 - (Xn @ Cn[s:s + 2048].T).max(1))
    else:
        mind = np.full(len(Xn), 2.0)
    picks = []
    for _ in range(min(k, len(Xn))):
        j = int(np.argmax(mind))
        picks.append(j)
        mind = np.minimum(mind, 1 - Xn @ Xn[j])
        mind[j] = -np.inf
    return np.asarray(picks, np.int64)


def select_batch(X: np.ndarray, typ: np.ndarray, labels, n: int, *, seed: int = 0, cold_start: int = 40,
                 shares: tuple[float, float, float] = (0.5, 0.25, 0.25), min_typ_pct: float = 10.0,
                 artifact: str | tuple | set = ARTIFACT, exclude: np.ndarray | None = None, C: float = 1.0,
                 explore_max: int = 20_000, probe: Probe | None = None) -> pd.DataFrame:
    """Next ``n`` cells to label. ``labels``: per row a class id, or None/"" when unlabelled (labels in
    ``NOT_TRAINING`` are answered but not used for training). ``shares`` = (uncertain, rare-class, unexplored).
    Returns rows ``idx, reason, pred, p_pred, margin`` (``pred`` etc. NaN in the cold-start phase)."""
    lab = pd.Series(labels, dtype=object).reset_index(drop=True)
    is_lab = lab.notna().to_numpy() & (lab.astype(str) != "").to_numpy()
    train = is_lab & ~lab.isin(NOT_TRAINING).to_numpy()
    avail = ~is_lab if exclude is None else ~is_lab & ~np.asarray(exclude, bool)
    y = lab[train].astype(str).to_numpy()
    counts = pd.Series(y).value_counts()
    cols = ["idx", "reason", "pred", "p_pred", "margin"]
    if n <= 0 or not avail.any():
        return pd.DataFrame(columns=cols)
    if train.sum() < cold_start or (counts >= 2).sum() < 2:
        idx = typiclust(X, typ, is_lab, avail, n, seed)
        return pd.DataFrame({"idx": idx, "reason": "typical", "pred": np.nan, "p_pred": np.nan, "margin": np.nan})

    probe = probe or Probe(X[train], y, C)
    cand = np.flatnonzero(avail)
    P = probe.proba(X[cand])
    srt = np.sort(P, 1)
    margin = srt[:, -1] - (srt[:, -2] if P.shape[1] > 1 else 0)
    pred = probe.classes[P.argmax(1)]
    p_pred = srt[:, -1]
    ok = typ[cand] >= np.percentile(typ[cand], min_typ_pct)
    used = np.zeros(len(cand), bool)
    rows: list[tuple[int, str]] = []

    real = counts.drop(labels=[artifact] if isinstance(artifact, str) else list(artifact), errors="ignore")
    minority = [c for c in real.index if real[c] < 0.5 * real.max()] if len(real) > 1 else []
    n_unc, n_rare = int(round(n * shares[0])), int(round(n * shares[1]))
    if not minority:
        n_unc, n_rare = n_unc + n_rare, 0
    n_exp = max(0, n - n_unc - n_rare)

    if n_rare:
        ci = [int(np.flatnonzero(probe.classes == c)[0]) for c in minority]
        score = P[:, ci].max(1)
        best_cls = np.asarray(minority, object)[P[:, ci].argmax(1)]
        m = np.flatnonzero(ok & ~used)
        top = m[np.argsort(-score[m], kind="stable")[: 10 * n_rare]]
        for j in top[_diverse_pick(X[cand[top]], score[top], n_rare, seed)]:
            used[j] = True
            rows.append((j, f"maybe {best_cls[j]} ({score[j]:.0%})"))
    if n_exp:
        m = np.flatnonzero(ok & ~used)
        if len(m) > explore_max:
            m = np.sort(np.random.default_rng(seed).choice(m, explore_max, replace=False))
        centers = np.vstack([X[train], X[cand[used]]])
        for j in m[_kcenter(X[cand[m]], centers, n_exp)]:
            used[j] = True
            rows.append((j, "unexplored"))
    need = n - len(rows)
    if need > 0:
        m = np.flatnonzero(ok & ~used)
        if len(m) < need:
            m = np.flatnonzero(~used)
        top = m[np.argsort(margin[m], kind="stable")[: 10 * need]]
        for j in top[_diverse_pick(X[cand[top]], -margin[top], need, seed)]:
            used[j] = True
            second = probe.classes[np.argsort(P[j])[-2]] if P.shape[1] > 1 else ""
            rows.append((j, f"unsure: {pred[j]} vs {second}"))
    j = np.asarray([r[0] for r in rows], np.int64)
    return pd.DataFrame({"idx": cand[j], "reason": [r[1] for r in rows], "pred": pred[j], "p_pred": p_pred[j],
                         "margin": margin[j]})


def artifact_mask(Zc: np.ndarray, Za: np.ndarray, sim_thr: float, p_art: np.ndarray | None = None,
                  p_thr: float = 0.5) -> np.ndarray:
    """Candidates to hide as artifact look-alikes: cosine similarity >= ``sim_thr`` to any cell labelled as an
    artifact (embedding part only, L2-normalised rows) or, once a probe exists, P(artifact) >= ``p_thr``."""
    hide = np.zeros(len(Zc), bool)
    if len(Za) and len(Zc):
        for s in range(0, len(Za), 1024):
            hide |= (Zc @ Za[s:s + 1024].T).max(1) >= sim_thr
    if p_art is not None:
        hide |= np.asarray(p_art) >= p_thr
    return hide


class Queue:
    """Serving-side state of the active-learning pool: maps reviewer labels onto pool rows, caches the probe
    (retrained only when the labels change) and answers next-batch / status / artifact-hiding requests."""

    def __init__(self, meta: pd.DataFrame, X: np.ndarray, zdim: int, params: dict | None = None):
        p = dict(params or {})
        self.meta = meta.reset_index(drop=True)
        self.X = np.asarray(X, np.float32)
        self.Zn = l2norm(self.X[:, :zdim])
        self.typ = self.meta.typ.to_numpy(np.float32)
        self.pos = pd.Series(np.arange(len(self.meta)), index=self.meta.cell_id.astype(str))
        self.batch = int(p.get("batch", 24))
        self.cold_start = int(p.get("cold_start", 40))
        self.shares = tuple(float(s) for s in p.get("shares", (0.5, 0.25, 0.25)))
        self.min_typ_pct = float(p.get("min_typ_pct", 10))
        self.C = float(p.get("C", 1.0))
        self.artifact = str(p.get("artifact_label", ARTIFACT))
        self.skip_labels = tuple(dict.fromkeys([self.artifact, *map(str, p.get("skip_labels", SKIP_LABELS))]))
        self.hide_sim = float(p.get("artifact_hide_sim", 0.55))
        self.hide_p = float(p.get("artifact_hide_p", 0.5))
        self.hide_p_min = int(p.get("artifact_probe_min", 10))  # skip-class labels needed before P(skip) is used
        self._key, self._probe, self._cv = None, None, None
        self._skip_key, self._skip = None, None

    def labels(self, cell_labels: dict) -> np.ndarray:
        lab = np.full(len(self.meta), None, object)
        s = pd.Series(cell_labels, dtype=object)
        s = s[s.index.astype(str).isin(self.pos.index) & s.notna()]
        lab[self.pos[s.index.astype(str)].to_numpy()] = s.astype(str).to_numpy()
        return lab

    @staticmethod
    def _train_mask(lab: np.ndarray) -> np.ndarray:
        s = pd.Series(lab, dtype=object)
        return (s.notna() & (s.astype(str) != "") & ~s.isin(NOT_TRAINING)).to_numpy()

    def probe(self, lab: np.ndarray) -> Probe | None:
        tr = self._train_mask(lab)
        key = hash((tuple(np.flatnonzero(tr)), tuple(lab[tr])))
        if key != self._key:
            counts = pd.Series(lab[tr]).value_counts()
            ok = tr.sum() >= self.cold_start and (counts >= 2).sum() >= 2
            self._key, self._cv = key, None
            self._probe = Probe(self.X[tr], lab[tr].astype(str), self.C) if ok else None
        return self._probe

    def lookalike(self, lab: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Pool ``rows`` that resemble non-diagnostic material: cosine >= ``hide_sim`` to a cell labelled with a
        skip class or, once >= ``hide_p_min`` such labels exist, P(any skip class) >= ``hide_p``."""
        sk = np.flatnonzero(pd.Series(lab, dtype=object).isin(self.skip_labels).to_numpy())
        pr, p_skip = self.probe(lab), None
        if pr is not None and len(sk) >= self.hide_p_min:
            ci = [i for i, c in enumerate(pr.classes) if c in self.skip_labels]
            if ci:
                p_skip = pr.proba(self.X[rows])[:, ci].sum(1)
        return artifact_mask(self.Zn[rows], self.Zn[sk], self.hide_sim, p_skip, self.hide_p)

    def cluster_mask(self, junk=(), keep=()) -> np.ndarray:
        """Pool cells in junk clusters: L2 marked junk, or L1 marked junk unless the L2 has its own real label."""
        junk, keep = {str(c) for c in junk}, {str(c) for c in keep}
        l2 = self.meta.l2.astype(str)
        return (l2.isin(junk) | (self.meta.l1.astype(str).isin(junk) & ~l2.isin(keep))).to_numpy()

    def skipped(self, lab: np.ndarray, junk=(), keep=()) -> np.ndarray:
        """Pool cells never queued (junk clusters + look-alikes); cached until labels or cluster triage change."""
        nz = np.flatnonzero(pd.notna(lab))
        key = hash((tuple(nz), tuple(lab[nz]), frozenset(map(str, junk)), frozenset(map(str, keep))))
        if key != self._skip_key:
            self._skip_key = key
            self._skip = self.cluster_mask(junk, keep) | self.lookalike(lab, np.arange(len(lab)))
        return self._skip

    def slide_of(self) -> np.ndarray:
        if "slide_uid" in self.meta:
            return self.meta.slide_uid.astype(str).to_numpy()
        return self.meta.cell_id.astype(str).str.rsplit("_", n=1).str[0].to_numpy()

    def next(self, cell_labels: dict, n: int | None = None, exclude=(), junk=(), keep=(),
             slide: str | None = None) -> pd.DataFrame:
        """Next batch; ``slide`` restricts it to that slide's pool cells (the model still learns from all labels)."""
        lab = self.labels(cell_labels)
        excl = self.skipped(lab, junk, keep).copy()
        if slide:
            excl |= self.slide_of() != str(slide)
        ex = pd.Index([str(c) for c in exclude])
        excl[self.pos[ex[ex.isin(self.pos.index)]].to_numpy()] = True
        n_lab = int(pd.Series(lab).notna().sum())
        b = select_batch(self.X, self.typ, lab, n or self.batch, seed=n_lab, cold_start=self.cold_start,
                         shares=self.shares, min_typ_pct=self.min_typ_pct, artifact=self.skip_labels, exclude=excl,
                         C=self.C, probe=self.probe(lab))
        return pd.concat([self.meta.iloc[b.idx.to_numpy()].reset_index(drop=True),
                          b.drop(columns="idx").reset_index(drop=True)], axis=1)

    def status(self, cell_labels: dict, cv: bool = True, junk=(), keep=()) -> dict:
        lab = self.labels(cell_labels)
        tr = self._train_mask(lab)
        pr = self.probe(lab)
        if cv and pr is not None and self._cv is None:
            self._cv = probe_cv(self.X[tr], lab[tr], self.C) or {}
        free = pd.isna(lab)
        return {"pool": len(lab), "answered": int((~free).sum()), "training": int(tr.sum()),
                "counts": pd.Series(lab[tr]).value_counts().to_dict(),
                "mode": "model" if pr is not None else "cold start", "cold_start": self.cold_start,
                "skipped_clusters": int((self.cluster_mask(junk, keep) & free).sum()),
                "skipped": int((self.skipped(lab, junk, keep) & free).sum()), "cv": self._cv or None}

    def hide(self, cell_ids, cell_labels: dict) -> np.ndarray:
        """Non-diagnostic look-alikes among ``cell_ids`` (False for cells outside the pool). Cluster triage is
        deliberately not applied here: an outlier of a junk cluster is exactly what the Candidates tab is for."""
        ids = pd.Index([str(c) for c in cell_ids])
        inp = ids.isin(self.pos.index)
        out = np.zeros(len(ids), bool)
        if inp.any():
            out[inp] = self.lookalike(self.labels(cell_labels), self.pos[ids[inp]].to_numpy())
        return out


def load_queue(bundle_dir, params: dict | None = None) -> Queue | None:
    import json
    from pathlib import Path

    b = Path(bundle_dir)
    if not ((b / "al_pool.parquet").exists() and (b / "al_X.npy").exists()):
        return None
    zdim = json.loads((b / "al_pool.json").read_text())["zdim"]
    return Queue(pd.read_parquet(b / "al_pool.parquet"), np.load(b / "al_X.npy"), zdim, params)
