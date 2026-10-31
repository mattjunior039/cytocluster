import numpy as np
import pandas as pd

from cytocluster.review import active as al
from cytocluster.utils.common import l2norm


def _labels(y, rows):
    lab = np.full(len(y), None, object)
    lab[rows] = np.asarray([f"c{v}" for v in y[rows]], object)
    return lab


def test_pool_features_and_morph_block():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(50, 8)).astype(np.float32)
    m = pd.DataFrame({"a": rng.normal(100, 30, 50), "b": rng.normal(0, 1, 50)})
    m.loc[3, "a"] = np.nan
    m.loc[4, "b"] = 1e9
    X = al.pool_features(Z, m, 0.5)
    assert X.shape == (50, 10) and np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X[:, :8], axis=1), 1, atol=1e-5)
    assert X[3, 8] == 0  # NaN -> median
    assert abs(X[4, 9] - 5 * 0.5 / np.sqrt(2)) < 1e-6  # clipped
    assert al.pool_features(Z, None).shape == (50, 8)
    assert al.pool_features(Z, m, 0).shape == (50, 8)


def test_sample_pool():
    g = np.repeat(np.arange(5), [1000, 500, 100, 20, 5])
    must = np.array([0, 1, 1624])
    p = al.sample_pool(g, 300, must, seed=1)
    assert len(p) == 300 and len(np.unique(p)) == 300 and (np.diff(p) > 0).all()
    assert set(must) <= set(p)
    per = np.bincount(g[p], minlength=5)
    assert per[3] >= 20 and per[4] == 5  # small groups fully represented
    assert len(al.sample_pool(g, 10_000)) == len(g)


def test_typicality_and_typiclust(blobs):
    X, y = blobs
    X = l2norm(X)
    typ = al.typicality(X, 10)
    out = np.vstack([X, l2norm(np.random.default_rng(1).normal(size=(3, X.shape[1])).astype(np.float32))])
    t2 = al.typicality(out, 10)
    assert t2[-3:].max() < np.median(t2[:-3])  # isolated points are atypical
    labelled = np.zeros(len(X), bool)
    labelled[np.flatnonzero(y == 0)[:2]] = True
    picks = al.typiclust(X, typ, labelled, ~labelled, 6, seed=0)
    assert len(picks) == 6 and len(set(picks)) == 6 and not labelled[picks].any()
    assert {1, 2, 3} <= set(y[picks])  # every unlabelled blob is reached
    assert (typ[picks] >= np.median(typ)).all()  # typical members are chosen


def test_kcenter():
    X = np.eye(4, dtype=np.float32)
    X = np.vstack([X, X[:1] + 0.01])
    picks = al._kcenter(X, X[:1], 3)
    assert 0 not in picks and 4 not in picks and len(set(picks)) == 3


def test_select_batch_cold_start(blobs):
    X, y = blobs
    X = l2norm(X)
    typ = al.typicality(X, 10)
    lab = _labels(y, [0, 1, 2])
    b = al.select_batch(X, typ, lab, 8, cold_start=40)
    assert len(b) == 8 and (b.reason == "typical").all()
    assert not np.isin(b.idx, [0, 1, 2]).any() and b.idx.is_unique
    assert {1, 2, 3} <= set(y[b.idx])  # spread over the unlabelled blobs


def test_select_batch_model_phase(blobs):
    X, y = blobs
    X = l2norm(X)
    typ = al.typicality(X, 10)
    rng = np.random.default_rng(0)
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), k, replace=False) for c, k in
                           [(0, 30), (1, 30), (2, 30), (3, 3)]])  # c3 is the rare class
    lab = _labels(y, rows)
    lab[rows[:2]] = "unsure"  # answered, not training
    excl = np.zeros(len(y), bool)
    excl[np.flatnonzero(y == 1)[:50]] = True
    b = al.select_batch(X, typ, lab, 12, cold_start=20, seed=0, exclude=excl)
    assert len(b) == 12 and b.idx.is_unique
    assert not np.isin(b.idx, rows).any() and not excl[b.idx].any()
    reasons = b.reason.str.split(" ").str[0]
    assert {"maybe", "unexplored", "unsure:"} <= set(reasons)
    rare = b[b.reason.str.startswith("maybe")]
    assert len(rare) == 3 and rare.reason.str.startswith("maybe c3 (").all() and (y[rare.idx] == 3).all()
    assert b.pred.notna().all() and ((b.p_pred > 0) & (b.p_pred <= 1)).all()
    # artifacts never count as a "rare" target
    lab2 = lab.copy()
    lab2[rows[2:5]] = al.ARTIFACT  # 3 artifact labels: a minority, but never a rare target
    b2 = al.select_batch(X, typ, lab2, 12, cold_start=20, seed=0)
    assert not b2.reason.str.startswith(f"maybe {al.ARTIFACT}").any()
    assert b2.reason.str.startswith("maybe c3").sum() == 3


def test_select_batch_exhausted():
    X = l2norm(np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32))
    b = al.select_batch(X, np.ones(5), ["a"] * 5, 3)
    assert b.empty and list(b.columns) == ["idx", "reason", "pred", "p_pred", "margin"]


def test_artifact_mask_and_probe_cv(blobs):
    X, y = blobs
    X = l2norm(X)
    hide = al.artifact_mask(X, X[y == 2][:2], 0.6)
    assert hide[y == 2].mean() > 0.9 and hide[y != 2].mean() < 0.05
    assert al.artifact_mask(X, X[:0], 0.6).sum() == 0
    assert al.artifact_mask(X, X[:0], 0.6, p_art=np.where(y == 1, 0.9, 0.1)).sum() == (y == 1).sum()
    cv = al.probe_cv(X, np.asarray([f"c{v}" for v in y], object))
    assert cv["balanced_accuracy"] > 0.95 and cv["classes"] == 4
    assert al.probe_cv(X[:4], ["a", "a", "a", "b"]) is None


def test_queue_triage(blobs):
    X, y = blobs
    X = l2norm(X)
    l1 = np.where(y < 2, "A", "B")
    meta = pd.DataFrame({"cell_id": [f"c{i}" for i in range(len(y))], "l1": l1,
                         "l2": [f"{a}.{v}" for a, v in zip(l1, y)], "typ": al.typicality(X, 10)})
    q = al.Queue(meta, X, X.shape[1], {"batch": 40, "cold_start": 1000, "artifact_hide_sim": 0.6})
    assert q.skip_labels == (al.ARTIFACT, "rbc")
    grp = lambda b: set(y[q.pos[b.cell_id].to_numpy()])  # noqa: E731
    assert grp(q.next({}, junk={"A"})) == {2, 3}                      # junk L1 drops both of its L2s
    assert grp(q.next({}, junk={"A"}, keep={"A.1"})) == {1, 2, 3}     # ...unless an L2 has a real label
    assert grp(q.next({}, junk={"B.2"})) == {0, 1, 3}
    st = q.status({}, junk={"A"})
    assert st["skipped"] == st["skipped_clusters"] == 300
    labs = {f"c{i}": "rbc" for i in np.flatnonzero(y == 3)[:2]}       # RBC look-alikes leave the queue
    assert grp(q.next(labs)) == {0, 1, 2}
    st = q.status(labs)
    assert st["skipped_clusters"] == 0 and 140 <= st["skipped"] <= 148
    cand = [f"c{i}" for i in range(len(y))]
    h = q.hide(cand, labs)                                            # Candidates: look-alikes only, never clusters
    assert h[y == 3].mean() > 0.9 and h[y != 3].mean() < 0.05
    assert not q.hide(cand, {}).any() and not q.hide(["nope"], labs).any()
    # model phase: rbc is never a "maybe" target either
    rng = np.random.default_rng(0)
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), k, replace=False) for c, k in
                           [(0, 30), (1, 30), (2, 3), (3, 3)]])
    labs = {f"c{i}": ("rbc" if y[i] == 3 else f"k{y[i]}") for i in rows}
    q2 = al.Queue(meta, X, X.shape[1], {"batch": 12, "cold_start": 20, "artifact_hide_sim": 0.6})
    b = q2.next(labs)
    assert len(b) == 12 and not b.reason.str.startswith("maybe rbc").any() and 3 not in grp(b)
    assert b.reason.str.startswith("maybe k2").sum() == 3


def test_al_sim(blobs):
    from cytocluster.review.al_sim import STRATEGIES, rare_classes, simulate, summarise

    X, y = blobs
    rng = np.random.default_rng(0)
    keep = np.concatenate([np.flatnonzero(y != 3), rng.choice(np.flatnonzero(y == 3), 20, replace=False)])
    X, y = l2norm(X[keep]), np.asarray([f"c{v}" for v in y[keep]])
    assert rare_classes(y, 0.2) == {"c3"}
    groups = np.arange(len(y)) % 6
    typ = al.typicality(X, 10)
    res = simulate(X, typ, y, groups, [12, 36], seeds=(0,), folds=2, batch=12, cold_start=12)
    sim = res[res.strategy != "all_labels"]
    assert set(sim.strategy) == set(STRATEGIES) and len(sim) == 4 * 2 * 2
    ceil = res[res.strategy == "all_labels"]
    assert len(ceil) == 2 and (ceil.classes_found == 4).all() and (ceil.balanced_accuracy > 0.9).all()
    assert res.balanced_accuracy.between(0, 1).all() and (res.classes_found <= 4).all()
    assert all(v == [12, 36] for v in sim.groupby(["strategy", "fold"]).n.apply(list))
    s = summarise(res)
    assert {"strategy", "n", "balanced_accuracy", "rare_found", "bal_acc_sd"} <= set(s.columns)
    assert (s.strategy == "all_labels").sum() == 1
    assert s[s.n == 36].balanced_accuracy.min() > 0.8
