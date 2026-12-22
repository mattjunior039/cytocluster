import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from cytocluster.utils.common import l2norm


def test_knn_excludes_self(blobs):
    from cytocluster.cluster.graph import knn

    X, _ = blobs
    idx, sim = knn(l2norm(X), 5)
    assert idx.shape == (len(X), 5)
    assert not (idx == np.arange(len(X))[:, None]).any()
    assert (np.diff(sim, axis=1) <= 1e-5).all()


def test_leiden_and_kmeans_recover_blobs(blobs):
    from cytocluster.cluster.graph import kmeans, knn, leiden

    X, y = blobs
    Xn = l2norm(X)
    idx, sim = knn(Xn, 15)
    assert adjusted_rand_score(y, leiden(idx, sim, 0.5)) > 0.9
    assert adjusted_rand_score(y, kmeans(Xn, 4)[0]) > 0.9


def test_fit_hierarchy_and_assign(blobs, cfg):
    from cytocluster.cluster.hier import assign_all, fit_hierarchy

    X, y = blobs
    Z = l2norm(X)
    cfg.cluster.l1_k = 4
    cells, stab, sweep = fit_hierarchy(Z, cfg, n_jobs=1)
    cells2, stab2, sweep2 = fit_hierarchy(Z, cfg, n_jobs=2)  # parallel runs must give identical results
    pd.testing.assert_frame_equal(cells, cells2)
    pd.testing.assert_frame_equal(stab, stab2)
    pd.testing.assert_frame_equal(sweep, sweep2)
    assert {"l1", "res", "k", "ari"} <= set(sweep.columns)
    assert adjusted_rand_score(y, cells.l1) > 0.9
    assert cells.l2.str.match(r"^C\d\d\.\d\d$").all()
    assert (cells.l2.str.split(".").str[0] == cells.l1).all()
    assert {"level", "cluster", "jaccard"} <= set(stab.columns)
    a = assign_all(Z[::2], cells.iloc[::2].reset_index(drop=True), Z, k=10)
    assert (a.l1.to_numpy()[::2] == cells.l1.to_numpy()[::2]).mean() > 0.98
    assert a.assign_conf.between(0, 1).all()


def test_stratified_subsample():
    from cytocluster.cluster.hier import stratified_subsample

    meta = pd.DataFrame({"slide_uid": ["a"] * 1000 + ["b"] * 50 + ["c"] * 400})
    s = stratified_subsample(meta, 300)
    got = meta.slide_uid.iloc[s].value_counts()
    assert len(s) == 300 and len(set(s)) == 300 and got["b"] == 50 and got["a"] == got["c"] == 125
    s = stratified_subsample(meta, 300, max_per=60)
    assert len(s) == 170 and meta.slide_uid.iloc[s].value_counts().max() == 60


def test_balanced_quota():
    from cytocluster.cluster.hier import balanced_quota

    assert balanced_quota([10, 3, 10], 15).tolist() == [6, 3, 6]
    q = balanced_quota([10, 3, 10], 16)
    assert q.sum() == 16 and q[1] == 3 and abs(q[0] - q[2]) <= 1
    assert balanced_quota([2, 3], 100).tolist() == [2, 3]


def test_single_slide_flag_adjusts_for_slide_size():
    from cytocluster.cluster.report import report_cards

    # slide a has 10x the cells of b; cluster X holds the same 50% of each slide -> not slide-specific
    cells = pd.DataFrame({"slide_uid": ["a"] * 1000 + ["b"] * 100,
                          "l1": ["X"] * 500 + ["Y"] * 500 + ["X"] * 50 + ["Y"] * 50})
    cards = report_cards(cells, "l1").set_index("cluster")
    assert cards.loc["X", "top_slide_frac"] > 0.9 and abs(cards.loc["X", "top_slide_frac_norm"] - 0.5) < 1e-9
    assert not cards.flag_single_slide.any()


def test_rare_scores_find_outliers(cfg):
    from cytocluster.rare.score import rare_scores

    rng = np.random.default_rng(0)
    Z = rng.normal(0, 1, (400, 16)).astype(np.float32)
    Z[:200, 0] += 10                      # two tight directional clusters (cosine space ignores norm)
    Z[200:, 1] += 10
    out = rng.choice(400, 8, replace=False)
    Z[out] += rng.normal(0, 8, (8, 16))
    l1 = np.where(np.arange(400) < 200, "C00", "C01")
    cfg.rare.methods = ["knn_dist", "lof", "iforest"]
    r = rare_scores(l2norm(Z), l1, None, cfg)
    top = set(np.argsort(-r.rare_score.to_numpy())[:20])
    assert len(top & set(out)) >= 6


def test_label_spreading(blobs):
    from cytocluster.propagate.labels import label_spreading

    X, y = blobs
    seeds = pd.Series([None] * len(y), dtype=object)
    for c in range(4):
        seeds.iloc[np.flatnonzero(y == c)[:3]] = f"t{c}"
    pred, conf, classes = label_spreading(l2norm(X), seeds, k=10)
    assert (pred == np.array([f"t{c}" for c in y])).mean() > 0.95


def test_batch_center_removes_offset():
    from cytocluster.batch.correct import choose_method, fit_batch_model
    from cytocluster.eval.probe import slide_leakage

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    b = rng.integers(0, 4, 600)
    X = rng.normal(0, 1, (3, 64))[y] * 3 + rng.normal(0, 1, (4, 64))[b] * 2 + rng.normal(0, 0.5, (600, 64))
    bm = fit_batch_model(X, b, "center", 16)
    assert slide_leakage(bm.transform(X, b), b)["slide_leakage"] < slide_leakage(fit_batch_model(X, b, "none", 16).transform(X, b), b)["slide_leakage"]
    m, rows = choose_method(X, b, y.astype(str), 16, candidates=("none", "center"))
    assert m == "center"


def test_eval_metrics(blobs):
    from cytocluster.eval.probe import cluster_eval, knn_eval, linear_probe

    X, y = blobs
    g = np.tile(np.arange(10), len(y) // 10)
    assert knn_eval(X, y, g, ks=(10,))["knn10_bacc"] > 0.95
    assert linear_probe(X, y, g, n_splits=3)["lin_bacc"] > 0.95
    assert cluster_eval(X, y, ks=(4,))["k4_nmi"] > 0.9


def test_simulation_cluster_beats_random(blobs):
    from cytocluster.cluster.graph import kmeans
    from cytocluster.eval.simulate import effort_curve

    X, y = blobs
    res = effort_curve(X, y.astype(str), lambda X_, k: kmeans(l2norm(X_), k)[0], ks=(4, 8))
    cr = res[res.method == "cluster_review"]
    assert (cr.final_bacc > 0.95).all()
    assert (cr.frac_clusters_resolved == 1.0).all()
    rnd = res[res.method != "cluster_review"]
    assert len(rnd) and cr.views.min() < rnd.views.max()


def test_review_selection(blobs):
    from cytocluster.review.select import boundary_exemplars, outlier_exemplars, typical_exemplars

    X, y = blobs
    Xn = l2norm(X)
    m = np.flatnonzero(y == 0)
    t = typical_exemplars(Xn[m], 5)
    assert len(t) == 5 and len(set(t)) == 5
    b = boundary_exemplars(Xn, y, 0, 4)
    assert set(b) <= set(m)
    o = outlier_exemplars(Xn, m, 3)
    assert set(o) <= set(m)


def test_curation_balances(blobs):
    from cytocluster.ssl.curate import curate

    X, y = blobs
    keep = np.concatenate([np.flatnonzero(y == 0), np.flatnonzero(y == 1)[:20]])  # imbalanced 150:20
    sel = curate(l2norm(X[keep]), 60, k1=2, k2=3)
    frac_minor = (y[keep][sel] == 1).mean()
    assert len(sel) == 60 and frac_minor > 0.25        # minority strongly up-weighted vs 20/170


def test_cluster_report(blobs):
    from cytocluster.cluster.report import report_cards, signature_text

    X, y = blobs
    df = pd.DataFrame({"l1": [f"C{v:02d}" for v in y], "slide_uid": np.random.default_rng(0).choice(["a", "b"], len(y)),
                       "nc_ratio": y * 0.1 + 0.1, "cell_area_um2": 1000 - y * 100.0})
    cards = report_cards(df, "l1")
    assert len(cards) == 4 and cards["size"].sum() == len(y)
    assert "N/C" in signature_text(cards.set_index("cluster").loc["C03"]) or len(signature_text(cards.iloc[0])) > 0


@pytest.mark.parametrize("mode", ["cls", "mean", "cls_mean", "last4"])
def test_pool_modes(mode):
    import torch

    from cytocluster.encoders.registry import pool

    f = {"cls": torch.randn(2, 8), "patch": torch.randn(2, 5, 8), "last4": torch.randn(2, 32)}
    assert pool(f, mode).shape[0] == 2


def test_paired_bacc_drop_ci():
    from cytocluster.eval.probe import paired_bacc_drop

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    good = np.where(rng.random(600) < 0.9, y, (y + 1) % 3)
    bad = np.where(rng.random(600) < 0.5, y, (y + 1) % 3)
    d, lo, hi = paired_bacc_drop(y, good, bad)
    assert lo > 0.25 and lo <= d <= hi
    d, lo, hi = paired_bacc_drop(y, good, good)
    assert d == lo == hi == 0


def test_fit_l2_selection(monkeypatch):
    import cytocluster.cluster.hier as H

    Z = np.random.default_rng(0).standard_normal((300, 8)).astype(np.float32)
    # 3 sub-clusters of unequal size whose raw ids are NOT size-ordered (largest has raw id 2)
    raw = np.r_[np.zeros(30, int), np.ones(70, int), np.full(200, 2)]
    monkeypatch.setattr(H, "knn", lambda X, k: (None, None))
    monkeypatch.setattr(H, "leiden", lambda idx, sim, res, seed, it: raw)
    monkeypatch.setattr(H, "merge_small", lambda Z, lab, m: lab)
    aris = {0.1: 0.55, 0.5: 0.62, 1.0: 0.63}
    monkeypatch.setattr(H, "bootstrap_stability",
                        lambda Zm, lab, *a, **k: (aris[a[1]], {0: 0.1, 1: 0.2, 2: 0.9}))
    args = (list(aris), 5, 1, 3, 0.8)
    lab, stab, sweep = H._fit_l2(Z, "C00", *args, target=0.75, seed=0, floor=None)
    assert set(lab) == {"C00.00"} and not stab[0]["stable"] and len(sweep) == 3
    lab, stab, _ = H._fit_l2(Z, "C00", *args, target=0.75, seed=0, floor=0.5)
    assert stab[0]["resolution"] == 0.5 and not stab[0]["stable"]  # coarsest within 0.02 of the best ARI
    jac = {r["cluster"]: r["jaccard"] for r in stab}
    assert jac == {"C00.00": 0.9, "C00.01": 0.2, "C00.02": 0.1}  # Jaccard follows the size relabelling
    lab, stab, _ = H._fit_l2(Z, "C00", *args, target=0.6, seed=0, floor=0.5)
    assert stab[0]["resolution"] == 1.0 and stab[0]["stable"]  # finest resolution meeting the target
    lab, stab, _ = H._fit_l2(Z, "C00", *args, target=0.75, seed=0, floor=0.7)
    assert set(lab) == {"C00.00"}


def test_lof_from_graph_matches_sklearn():
    from sklearn.neighbors import LocalOutlierFactor

    from cytocluster.cluster.graph import knn
    from cytocluster.rare.score import lof_from_graph

    rng = np.random.default_rng(0)
    Z = np.r_[rng.standard_normal((400, 16)), rng.standard_normal((5, 16)) * 4 + 3].astype(np.float32)
    k = 20
    idx, sim = knn(Z, k)
    ours = lof_from_graph(idx, np.clip(1.0 - sim.astype(np.float64), 0, None))
    ref = -LocalOutlierFactor(n_neighbors=k, metric="cosine").fit(Z).negative_outlier_factor_
    assert np.corrcoef(ours, ref)[0, 1] > 0.999 and np.allclose(ours, ref, rtol=1e-3)


def test_name_clusters_debias():
    from cytocluster.naming.zeroshot import name_clusters

    rng = np.random.default_rng(0)
    T = np.eye(3, 8)
    T[2] += 0.5  # class "c" is close to every image (prior bias)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    cl = np.repeat([0, 1], 50)
    E = np.r_[np.tile(T[0], (50, 1)), np.tile(T[1], (50, 1))] * 0.3 + 0.5 * T[2] + rng.normal(0, 0.01, (100, 8))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    raw = name_clusters(E, cl, ["a", "b", "c"], T, debias=False)
    assert (raw.name1 == "c").all()
    deb = name_clusters(E, cl, ["a", "b", "c"], T)
    assert deb.name1.tolist() == ["a", "b"] and (deb.raw_name1 == "c").all()


def test_validate_zeroshot():
    import pandas as pd

    from cytocluster.naming.zeroshot import validate_zeroshot

    rng = np.random.default_rng(0)
    T = np.eye(3, 8)
    lab = pd.Series(["asc_h_hsil"] * 40 + ["benign_unspecified"] * 60)
    E = np.where(lab.to_numpy()[:, None] == "asc_h_hsil", T[0], T[1]) + rng.normal(0, 0.2, (100, 8))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    good = validate_zeroshot(E, lab, ["asc_h_hsil", "squamous_superficial", "rbc"], T, E)
    assert good["n_abnormal"] == 40 and good["auroc_abnormal_debiased"] > 0.95 and good["auroc_hsil_raw"] > 0.95
    bad = validate_zeroshot(E, lab, ["squamous_superficial", "asc_h_hsil", "rbc"], T, E)  # prompts swapped
    assert bad["auroc_abnormal_debiased"] < 0.1


def test_compartments(cfg, monkeypatch):
    import cytocluster.cli as cli

    cells = pd.DataFrame({"cell_id": [f"c{i}" for i in range(10)], "slide_uid": ["a"] * 10})
    ci = pd.DataFrame({"cell_id": cells.cell_id, "is_small": [True] * 4 + [False] * 6})
    monkeypatch.setattr(cli, "_crop_index", lambda cfg, uids=None: ci)
    cfg.cluster.compartments = True
    cfg.cluster.compartment_min_cells = 3
    assert cli._compartments(cfg, cells).tolist() == ["S"] * 4 + ["E"] * 6
    cfg.cluster.compartment_min_cells = 5  # too few small objects -> single compartment
    assert set(cli._compartments(cfg, cells)) == {"C"}
    cfg.cluster.compartments = False
    assert set(cli._compartments(cfg, cells)) == {"C"}


def test_fit_atypia_within_slide():
    from cytocluster.rare.atypia import fit_atypia, score_cells, within_slide_auc

    rng = np.random.default_rng(0)
    d = 32
    direction = rng.normal(0, 1, d)
    X, y, g = [], [], []
    for s in range(5):
        offset = rng.normal(0, 2, d)  # strong slide effect
        for lab, n in (("benign", 40), ("lsil", 15), ("hsil", 15)):
            shift = {"benign": 0, "lsil": 1.0, "hsil": 2.0}[lab]
            X.append(rng.normal(0, 1, (n, d)) + offset + shift * direction)
            y += [lab] * n
            g += [f"s{s}"] * n
    X, y, g = np.vstack(X).astype(np.float32), np.array(y, object), np.array(g)
    bg = rng.normal(0, 1, (200, d)).astype(np.float32) - 3 * direction
    model, res, oof = fit_atypia(X, y, g, bg, C_grid=(0.1,))
    assert res.selected.sum() == 1 and res.auc_within.max() > 0.85
    auc, n = within_slide_auc((y != "benign").astype(int), oof, g)
    assert n == 5 and auc > 0.85
    sc = score_cells(model, np.vstack([X, bg]))
    assert {"atypia_score", "atypia_raw", "p_cell", "p_hsil"} <= set(sc) and res.gate_auc.iloc[0] > 0.9 and sc.atypia_score.between(0, 1).all()
    assert sc.atypia_score[len(X):].mean() < sc.atypia_score[:len(X)][y != "benign"].mean()


def test_candidate_list():
    from cytocluster.review.build import candidate_list

    cells = pd.DataFrame({"cell_id": [f"c{i}" for i in range(8)], "slide_uid": list("aaaabbbb"),
                          "l1": "C00", "l2": "C00.00", "rare_score": [8, 7, 6, 5, 4, 3, 2, 1],
                          "atypia_score": [0.1, 0.2, 0.3, 0.9, 0.1, 0.8, 0.2, 0.3]})
    c = candidate_list(cells, n_rare=2, per_slide=1)
    assert set(c.cell_id) == {"c0", "c1", "c3", "c5"}
    assert c.set_index("cell_id").why.to_dict()["c0"] == "outlier" and c.cell_id.is_unique
    assert set(c[c.why == "atypia"].slide_uid) == {"a", "b"}



def test_candidate_cleanup(tmp_path):
    from cytocluster.review.build import candidate_list, crop_lum_p95, diverse_order, spatial_dedupe
    from cytocluster.store.crops import ShardWriter, _encode

    # spatial: c1 is 10 um from better-ranked c0 (same slide) -> dropped; c2 is on another slide -> kept
    d = pd.DataFrame({"cell_id": ["c0", "c1", "c2", "c3"], "slide_uid": list("aaba"), "cx": [0, 40, 40, 1000],
                      "cy": 0, "mpp": 0.25})
    assert list(spatial_dedupe(d, 48).cell_id) == ["c0", "c2", "c3"]
    assert len(spatial_dedupe(d, 0)) == 4 and len(spatial_dedupe(d.drop(columns="mpp"), 48)) == 4
    # diversity: 30 near-identical "bubbles" ranked first must not crowd out the other look
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, .01, (30, 4)) + [5, 0, 0, 0], rng.normal(0, .01, (10, 4)) + [0, 5, 0, 0]])
    o = diverse_order(Z, 2)
    assert sorted(o) == list(range(40)) and {o[0], o[1]} == {0, 30} and (np.diff(o[:10][o[:10] >= 30]) > 0).all()
    assert (diverse_order(Z, 0) == np.arange(40)).all()
    # brightness: a dark crop is measured < 100, a glass-background crop > 200
    w = ShardWriter(tmp_path, "S", 1)
    for k, v in (("dark", 40), ("bright", 230)):
        w.add(k, {"jpg": _encode(np.full((32, 32, 3), v, np.uint8), "jpg")})
    idx = w.close().assign(shard_dir=str(tmp_path))
    lum = crop_lum_p95(idx, workers=2)
    assert lum[0] < 100 < 200 < lum[1]
    # end to end: dark outlier and the duplicate are cleaned, quota refilled from the oversampled pool
    n = 6
    cells = pd.DataFrame({"cell_id": ["dark", "bright"] + [f"x{i}" for i in range(n)],
                          "slide_uid": "a", "l1": "C00", "l2": "C00.00", "rare_score": np.arange(n + 2)[::-1] + 1.0,
                          "cx": [0, 10000] + [10000 + 10 * (i == 0) + 1000 * (i + 1) * (i > 0) for i in range(n)],
                          "cy": 0.0, "mpp": 0.25})
    sh = pd.DataFrame([{"shard": None, "shard_dir": None, "off_jpg": None, "len_jpg": None}] * n)
    cells = cells.join(pd.concat([idx.drop(columns="cell_id"), sh], ignore_index=True))
    c = candidate_list(cells, n_rare=3, per_slide=0, oversample=3, dedupe_um=48, min_lum_p95=100)
    assert list(c.cell_id) == ["bright", "x1", "x2"] and c.why.eq("outlier").all()


def test_combined_embeddings(tmp_path):
    from cytocluster.cli import _load_slide_embeddings
    from cytocluster.config import load_config, outputs_dir

    cfg = load_config(None, [f"paths.root={tmp_path}", "run.tag=t"])
    rng = np.random.default_rng(0)
    full = {}
    for name, dim, order in (("a", 4, [0, 1, 2, 3]), ("b", 6, [3, 1, 0])):  # b: other order, misses c2
        d = outputs_dir(cfg, "embed", name)
        ids = [f"c{i}" for i in order]
        e = rng.normal(size=(len(ids), dim)).astype(np.float32)
        np.save(d / "S1.npy", e)
        pd.DataFrame({"cell_id": ids}).to_parquet(d / "S1.ids.parquet")
        full[name] = dict(zip(ids, e))
    emb = _load_slide_embeddings(cfg, "a+b")
    cells, X = emb.cells, emb.take(np.arange(len(emb)))
    assert X.shape == (3, 10) and emb.shape == (3, 10) and set(cells.cell_id) == {"c0", "c1", "c3"}
    np.testing.assert_allclose(emb.take([2, 0]), X[[2, 0]])
    np.testing.assert_allclose(next(iter(emb))[1], X)
    for k, cid in enumerate(cells.cell_id):
        for name, sl in (("a", slice(0, 4)), ("b", slice(4, 10))):
            v = full[name][cid]
            np.testing.assert_allclose(X[k, sl], v / np.linalg.norm(v), atol=2e-3)


def test_rare_reference_mode_matches_full():
    from cytocluster.rare.score import score_block, score_block_ref
    from cytocluster.utils.common import l2norm

    rng = np.random.default_rng(0)
    centers = rng.normal(size=(5, 16))
    Z = centers[rng.integers(0, 5, 3000)] + rng.normal(size=(3000, 16)) * 0.15
    Z[:10] = rng.normal(size=(10, 16))  # isolated outliers between the tight clusters
    Z = l2norm(Z.astype(np.float32))
    full = score_block(Z, None, ["knn_dist", "lof", "iforest"], 10)
    ref_all = score_block_ref(Z, ["knn_dist", "lof", "iforest"], 10, ref_n=len(Z), chunk=700)
    assert np.corrcoef(full["knn_dist"], ref_all["knn_dist"])[0, 1] > 0.99
    assert np.corrcoef(full["lof"], ref_all["lof"])[0, 1] > 0.95
    sub = score_block(Z, None, ["knn_dist", "lof", "iforest"], 10, ref_max=1000)
    for m in ("knn_dist", "lof"):
        assert len(set(np.argsort(-sub[m])[:20]) & set(range(10))) >= 8, m


def test_assign_all_memmap_rows(tmp_path):
    import pandas as pd

    from cytocluster.cluster.hier import assign_all
    from cytocluster.utils.common import l2norm, load_l2norm

    rng = np.random.default_rng(1)
    centers = rng.normal(size=(3, 8)) * 3
    y = rng.integers(0, 3, 1000)
    Z = (centers[y] + rng.normal(size=(1000, 8))).astype(np.float32)
    np.save(tmp_path / "Z.npy", Z)
    Zm = np.load(tmp_path / "Z.npy", mmap_mode="r")
    np.testing.assert_allclose(load_l2norm(Zm, chunk=77), l2norm(Z), rtol=1e-5, atol=1e-6)
    ref = pd.DataFrame({"l2": np.array(["E00.0", "E00.1", "E01.0"])[y[:300]]})
    rows = np.arange(300, 1000)[::-1]
    a = assign_all(Z[:300], ref, Zm, k=5, rows=rows)
    b = assign_all(Z[:300], ref, Z[rows], k=5)
    assert (a.l2.values == b.l2.values).all() and np.allclose(a.assign_conf, b.assign_conf)
    assert (a.l2.values == np.array(["E00.0", "E00.1", "E01.0"])[y[rows]]).mean() > 0.95
    assert set(a.l1) <= {"E00", "E01"} and (a.l1 == a.l2.str[:3]).all()


def test_evaluate_clusters():
    import pandas as pd

    from cytocluster.eval.clusters import evaluate, is_abnormal

    rng = np.random.default_rng(0)
    n = 2000
    slide = rng.choice(["A", "B", "C", "D"], n)
    lab = rng.choice(["benign_unspecified", "asc_h_hsil"], n, p=[0.95, 0.05])
    l2 = np.where(lab == "asc_h_hsil", "E01.0", rng.choice(["E00.0", "E00.1"], n))
    cl = pd.DataFrame({"cell_id": np.arange(n).astype(str), "slide_uid": slide, "l2": l2, "compartment": "E"})
    cl["l1"] = cl.l2.str[:3]
    proxy = pd.DataFrame({"cell_id": cl.cell_id, "label": lab})
    aty = pd.DataFrame({"cell_id": cl.cell_id, "atypia_score": (lab == "asc_h_hsil") + rng.random(n) * 0.1})
    s, table = evaluate(cl, proxy, aty)
    assert s["l2_purity"] == 1.0 and s["l2_abnormal_in_enriched"] == 1.0 and s["l1_ami"] > 0.9
    assert s["l2_top_slide_frac_norm"] < 0.4 and s["l2_frac_single_slide"] == 0
    assert s["atypia_top_in_ge5x"] == 1.0
    assert table.set_index("label").loc["asc_h_hsil", "l2_best_precision"] == 1.0
    assert list(is_abnormal(pd.Series(["asc_us_lsil", "benign_unspecified", "nilm", "hsil"]))) == [True, False, False, True]
    # one slide per cluster => full leakage
    cl2 = cl.assign(l2=cl.slide_uid.radd("E0."), l1="E00")
    assert evaluate(cl2)[0]["l2_frac_single_slide"] == 1.0


def test_atypia_gate_threshold_keeps_abnormal_cells():
    from cytocluster.rare.atypia import fit_atypia

    rng = np.random.default_rng(0)
    d = 16
    centres = {"benign": 0.0, "lsil": 2.0, "hsil": 4.0}
    X, y, g = [], [], []
    for s in range(6):
        for c, mu in centres.items():
            X.append(rng.normal(mu, 1.0, (30, d)))
            y += [c] * 30
            g += [f"s{s}"] * 30
    X, y, g = np.vstack(X), np.array(y, object), np.array(g)
    X_bg = rng.normal(-4.0, 1.0, (300, d))
    model, res, _ = fit_atypia(X, y, g, X_bg, C_grid=(0.1,), gate_keep=0.9)
    assert model.gate_thr is not None and 0 < model.gate_thr < 1
    sc = model.score(np.vstack([X, X_bg]))
    abn = np.r_[y != "benign", np.zeros(len(X_bg), bool)]
    assert (sc.p_cell[abn] >= model.gate_thr).mean() >= 0.85
    assert sc.atypia_score[abn].median() > sc.atypia_score[len(X):].quantile(0.95)
    full = sc.p_cell >= model.gate_thr
    assert np.allclose(sc.atypia_score[full], sc.atypia_raw[full])


def test_heldout_eval_metrics():
    from cytocluster.eval.heldout import evaluate_heldout
    from cytocluster.review.build import heldout_sample

    a, b = heldout_sample(1000, 50, 3), heldout_sample(1000, 50, 3)
    assert len(a) == 50 and len(set(a)) == 50 and (a == b).all() and (np.diff(a) > 0).all()
    assert len(heldout_sample(10, 50)) == 10 and len(heldout_sample(10, 0)) == 0
    truth = pd.DataFrame({"cell_id": ["a", "b", "c", "d", "a", "b", "c"], "reviewer": ["X"] * 4 + ["Y"] * 3,
                          "label": ["p", "q", "q", "unsure", "p", "q", "p"]})
    pred = pd.DataFrame({"cell_id": ["a", "b", "c", "d"], "label": ["p", "q", None, "p"]})
    s, per_class, cells = evaluate_heldout(truth, pred)
    x = s["reviewers"]["X"]
    assert x["n"] == 3 and abs(x["coverage"] - 2 / 3) < 1e-9 and x["accuracy_covered"] == 1.0
    assert abs(x["accuracy_all"] - 2 / 3) < 1e-9 and s["n_unsure"] == 1
    assert s["inter_reviewer"]["X|Y"]["n"] == 3 and abs(s["inter_reviewer"]["X|Y"]["agreement"] - 2 / 3) < 1e-9
    q = per_class[(per_class.reviewer == "X") & (per_class.label == "q")].iloc[0]
    assert q.n == 2 and q.abstained == 1 and q.recall == 0.5
