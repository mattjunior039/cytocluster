"""End-to-end: manifest -> qc -> detect -> crops -> morph -> embed -> batch -> cluster -> rare -> review bundle ->
review app (HTTP) -> propagate, on two synthetic slides with the threshold detector and a random-init CytoFM."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import ThresholdBackend, make_slide_image
from typer.testing import CliRunner

from cytocluster.cli import app
from cytocluster.io.slides import ArraySlide

pytestmark = pytest.mark.slow


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    slides = tmp_path / "slides"
    slides.mkdir()
    images = {}
    for i in range(2):
        (slides / f"case{i}.svs").write_bytes(bytes([i]) * 4096)
        images[f"case{i}.svs"] = make_slide_image(2048, 40, seed=i)[0]
    monkeypatch.setattr("cytocluster.io.slides.open_slide", lambda p: ArraySlide(images[p.split("/")[-1]], mpp=0.25))
    monkeypatch.setattr("cytocluster.detect.backends.build_backends", lambda cfg, dev: [ThresholdBackend()])
    ov = [f"paths.root={tmp_path}", f"paths.project={tmp_path}/proj", f"paths.slide_dirs=[{slides}]",
          "paths.geojson_dirs=[]", "run.tag=e2e", "run.num_workers=0", "run.device=cpu",
          "detect.tile_px=512", "detect.overlap_px=200", "crops.shard_size=32",
          "paths.cytofm_weights=null", "embed.batch_size=16", "embed.fp16=false", "embed.pooling=cls",
          "batch.method=center", "batch.pca_dim=16",
          "cluster.l1_method=kmeans", "cluster.l1_k=2", "cluster.knn=8", "cluster.bootstrap=2",
          "cluster.min_cluster_size=4", "cluster.l2_min_cells=30", "cluster.l2_resolutions=[0.5,1.0]",
          "cluster.subsample=60", "cluster.max_per_slide=30",
          "rare.min_l1_size=10", "rare.knn=5", "rare.top_frac=0.1",
          "review.purity_sample=10", "review.exemplars_typical=4", "review.exemplars_boundary=2", "review.heldout_n=6",
          "propagate.per_cluster=20"]
    args = [x for o in ov for x in ("-o", o)]
    runner = CliRunner()

    def run(*cmd):
        r = runner.invoke(app, [*cmd, *args], catch_exceptions=False)
        assert r.exit_code == 0, r.output
        return r.output

    run.overrides = ov
    return run, tmp_path / "proj" / "outputs" / "e2e"


def test_full_pipeline(pipeline, monkeypatch):
    run, out = pipeline
    assert "2 unique slides" in run("manifest", "--no-metadata")
    man = pd.read_parquet(out / "manifest" / "manifest.parquet")
    assert "case0" not in "".join(man.slide_uid)                   # pseudonymous ids only
    for step in ["qc", "detect", "crops", "morph", "embed"]:
        run(step)
    n_cells = sum(len(pd.read_parquet(p)) for p in (out / "detect").glob("*.parquet"))
    assert 70 <= n_cells <= 82
    run("embed")                                                   # idempotent: skips finished slides
    run("batch")
    run("cluster")
    cl = pd.read_parquet(out / "cluster" / "cells.parquet")
    assert len(cl) == n_cells and cl.in_subsample.sum() == 60 and cl.l1.nunique() == 2
    run("rare")
    _patch_label_sets(monkeypatch, out)
    run("atypia", "-o", "atypia.public=[]", "-o", "atypia.n_background=20", "-o", "atypia.C_grid=[0.1]")
    aty = pd.read_parquet(out / "atypia" / "atypia.parquet")
    assert len(aty) == n_cells and aty.atypia_score.between(0, 1).all()
    run("review-build", "-o", "atypia.top_per_slide=3")
    bundle = out / "review" / "bundle"
    for f in ["clusters.parquet", "exemplars.parquet", "purity_pool.parquet", "crop_index.parquet", "bundle.json"]:
        assert (bundle / f).exists(), f
    assert "atypia_enrichment" in pd.read_parquet(bundle / "clusters.parquet")
    cand = pd.read_parquet(bundle / "rare.parquet")
    assert cand.why.str.contains("atypia").sum() >= 3 and cand.cell_id.is_unique
    db = _exercise_app(out, bundle)
    _check_slides(out, bundle, db, run)
    lab = pd.read_parquet(out / "cluster" / "cells.parquet")[["cell_id"]].iloc[::2]
    lab["label"] = np.where(np.arange(len(lab)) % 3 == 0, "asc_h_hsil", "benign_unspecified")
    (out / "labels").mkdir(exist_ok=True)
    lab.to_parquet(out / "labels" / "proxy.parquet")
    assert "l2_purity" in run("evaluate")
    ev = json.loads((out / "cluster" / "eval.json").read_text())
    assert ev["n_cells"] == n_cells and ev["n_labelled"] == len(lab) and 0 <= ev["l2_top_slide_frac_norm"] <= 1
    assert "atypia_max_l2_enrichment" in ev and (out / "cluster" / "eval_labels.csv").exists()
    sim = run("al-sim", "--oracle", "proxy,l2", "--pool", "200", "--budgets", "10,20", "--seeds", "1", "--folds", "2")
    assert "hybrid" in sim and (out / "review" / "al_sim" / "proxy_summary.csv").exists()
    assert set(pd.read_csv(out / "review" / "al_sim" / "l2.csv").strategy) >= {"random", "hybrid"}
    run("propagate")
    lab = pd.read_parquet(out / "propagate" / "labels.parquet")
    assert len(lab) == n_cells and lab.label.notna().mean() > 0.4 and lab.cell_id.equals(cl.cell_id)
    assert "cluster_review" in set(lab.source) and lab.model_label.notna().all()
    st = json.loads((out / "propagate" / "status.json").read_text())
    assert st["state"] == "done" and st["n_cells"] == n_cells
    assert pd.read_parquet(out / "propagate" / "slide_labels.parquet").n.sum() == n_cells
    run("heldout-eval")
    hv = json.loads((out / "propagate" / "heldout_eval.json").read_text())
    assert set(hv["reviewers"]) == {"MF", "PATH"} and hv["reviewers"]["PATH"]["n"] == 1 and hv["reviewers"]["MF"]["n"] == 1 and hv["n_unsure"] == 1
    assert (out / "propagate" / "heldout_eval_cells.csv").exists()
    _exercise_propagate_button(out, bundle, db, run)
    # a combined-encoder variant shares crops/embeddings but writes its own downstream outputs
    v = ("-o", "embed.name=cytofm+alt", "-o", "run.variant=combo")
    run("embed", "-o", "embed.name=alt", "-o", "embed.fov_um=48")
    one = sorted((out / "embed" / "alt").glob("*.ids.parquet"))[0]
    one.rename(one.with_suffix(".bak"))                            # a failed embed task must not drop a slide
    with pytest.raises(AssertionError, match="not embedded"):
        run("batch", *v)
    one.with_suffix(".bak").rename(one)
    run("batch", *v)
    run("cluster", *v)
    run("atypia", *v, "-o", "atypia.public=[]", "-o", "atypia.n_background=20", "-o", "atypia.C_grid=[0.1]")
    vd = out / "variants" / "combo"
    assert len(pd.read_parquet(vd / "cluster" / "cells.parquet")) == n_cells
    assert len(pd.read_parquet(vd / "atypia" / "atypia.parquet")) == n_cells
    assert (vd / "atypia" / "alt__geojson.npy").exists()
    run("evaluate", *v)
    assert json.loads((vd / "cluster" / "eval.json").read_text())["atypia"].startswith(str(vd))
    assert pd.read_parquet(out / "cluster" / "cells.parquet").equals(cl)  # base variant untouched


def _patch_label_sets(monkeypatch, out):
    """Synthetic 'annotations': 15 pipeline crops per slide, 5 of each class (geojson label names)."""
    idx = pd.concat([pd.read_parquet(p) for p in sorted((out / "crops").glob("*.index.parquet"))])
    lab = idx.groupby("slide_uid").head(15).copy()
    lab["label"] = np.tile(["benign_unspecified", "asc_us_lsil", "asc_h_hsil"], len(lab) // 3 + 1)[:len(lab)]
    lab["group"] = lab.slide_uid
    monkeypatch.setattr("cytocluster.cli._label_sets", lambda cfg, names: {"geojson": lab.reset_index(drop=True)})


def _exercise_app(out, bundle):
    from fastapi.testclient import TestClient

    from cytocluster.config import PACKAGE_ROOT
    from cytocluster.review.app import create_app, export_labels

    db = out / "review" / "review.sqlite"
    client = TestClient(create_app(str(bundle), str(db), str(PACKAGE_ROOT / "configs" / "taxonomy.yaml"),
                                   batch_n=10))
    H = {"X-Reviewer": "MF"}
    assert client.get("/").status_code == 200
    classes = [c["id"] for c in client.get("/api/taxonomy").json()["classes"]]
    assert classes
    r = client.post("/api/taxonomy", json={"id": "Test Class"}, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["id"] == "test_class"
    l1 = client.get("/api/clusters", params={"level": "l1"}).json()
    assert len(l1) == 2
    cid = l1[0]["cluster"]
    detail = client.get(f"/api/cluster/{cid}").json()
    assert detail["exemplars"]["typical"] and detail["children"]
    cell = detail["exemplars"]["typical"][0]
    for kind, ctype in [("jpg", "image/jpeg"), ("mask.png", "image/png")]:
        r = client.get(f"/img/{cell}.jpg", params={"kind": kind})
        assert r.status_code == 200, (kind, r.text)
        assert r.headers["content-type"] == ctype and len(r.content) > 100
    # context crops exist only for cell groups; synthetic cells are singletons
    assert client.get(f"/img/{cell}.jpg", params={"kind": "ctx.jpg"}).status_code == 404
    assert client.get("/img/nope.jpg").status_code == 404
    # purity before labelling is refused
    assert client.post(f"/api/cluster/{cid}/purity", json={"cells": []}, headers=H).status_code == 400
    st = client.post(f"/api/cluster/{cid}/label", json={"label": classes[0]}, headers=H).json()
    assert st["label"] == classes[0] and st["decision"] == "more"
    batch = client.get(f"/api/cluster/{cid}/purity_batch").json()["cells"]
    assert 0 < len(batch) <= 10 and cell not in batch               # exemplars never reused for purity
    st = client.post(f"/api/cluster/{cid}/purity", json={"cells": batch, "disagree": []}, headers=H).json()
    assert st["n"] == len(batch) and st["agree"] == len(batch)
    while st["decision"] == "more":                                  # keep sampling until the Wilson rule decides
        b2 = client.get(f"/api/cluster/{cid}/purity_batch").json()["cells"]
        if not b2:
            break
        st = client.post(f"/api/cluster/{cid}/purity", json={"cells": b2, "disagree": []}, headers=H).json()
    assert st["decision"] == "accept"
    assert set(client.get(f"/api/cluster/{cid}/purity_batch").json()["cells"]).isdisjoint(batch)
    rare = client.get("/api/rare", params={"n": 5}).json()
    assert rare["total"] > 0
    rc = rare["cells"][0]["cell_id"]
    assert client.post(f"/api/cell/{rc}/label", json={"label": "test_class"}, headers=H).json()["ok"]
    assert client.get("/api/rare").json()["total"] == rare["total"] - 1
    assert client.post(f"/api/cluster/{cid}/flag", json={"kind": "merge", "target": l1[1]["cluster"]},
                       headers=H).json()["ok"]
    csv = client.get("/api/export").text
    assert "accepted" in csv and cid in csv
    prog = client.get("/api/progress").json()
    assert prog["accepted"].get("l1") == 1 and prog["cell_labels"] == 1
    cluster_labels, cell_labels = export_labels(str(db))
    assert cluster_labels == {cid: classes[0]} and cell_labels[rc] == "test_class"
    # held-out: blind, per reviewer, kept out of every training pool and out of training even if labelled elsewhere
    held = pd.read_parquet(bundle / "heldout.parquet").cell_id.tolist()
    assert len(held) == 6 and len(set(held)) == 6
    shown = set(pd.read_parquet(bundle / "purity_pool.parquet").cell_id) | set(pd.read_parquet(bundle / "al_pool.parquet").cell_id)
    assert not shown & set(held) and not set(pd.read_parquet(bundle / "rare.parquet").cell_id) & set(held)
    ho = client.get("/api/heldout", headers=H).json()
    assert [c["cell_id"] for c in ho["cells"]] == held and ho["done"] == 0 and set(ho["cells"][0]) == {"cell_id", "label"}
    assert client.get(f"/img/{held[0]}.jpg").status_code == 200
    assert client.post(f"/api/heldout/{rc}", json={"label": "test_class"}, headers=H).status_code == 404
    for lab_ in ("asc_us_lsil", "test_class"):                     # relabelling: latest wins
        assert client.post(f"/api/heldout/{held[0]}", json={"label": lab_}, headers=H).json()["ok"]
    client.post(f"/api/heldout/{held[1]}", json={"label": "unsure"}, headers=H)
    ho = client.get("/api/heldout", headers=H).json()
    assert ho["done"] == 2 and ho["cells"][0]["label"] == "test_class"
    assert client.get("/api/heldout", headers={"X-Reviewer": "XY"}).json()["done"] == 0
    client.post(f"/api/cell/{held[2]}/label", json={"label": "test_class"}, headers=H)
    assert not set(held) & set(export_labels(str(db))[1])
    assert not set(held) & {c["cell_id"] for c in client.get("/api/rare", params={"n": 500}).json()["cells"]}
    # active-learning queue: cold start = typical, unlabelled, servable cells
    assert (bundle / "al_X.npy").exists() and (bundle / "al_pool.parquet").exists()
    nb = client.get("/api/al/next", params={"n": 6}).json()
    ids = [c["cell_id"] for c in nb["cells"]]
    assert len(ids) == 6 and {c["reason"] for c in nb["cells"]} == {"typical"} and nb["status"]["mode"] == "cold start"
    assert not set(ids) & set(cell_labels) and client.get(f"/img/{ids[0]}.jpg").status_code == 200
    for i, lab_ in zip(ids, ["unsure", "debris_artifact", "debris_artifact", "test_class", "test_class", "test_class"]):
        client.post(f"/api/cell/{i}/label", json={"label": lab_, "context": "active"}, headers=H)
    assert ids[0] not in export_labels(str(db))[1]                  # "unsure" is answered, not a class
    st_al = client.get("/api/al/status").json()
    assert st_al["counts"]["debris_artifact"] == 2 and st_al["counts"]["test_class"] == 4
    c2 = TestClient(create_app(str(bundle), str(db), str(PACKAGE_ROOT / "configs" / "taxonomy.yaml"),
                               active={"cold_start": 5, "batch": 8, "artifact_hide_sim": 1.01}))
    nb2 = c2.get("/api/al/next").json()
    assert nb2["status"]["mode"] == "model" and len(nb2["cells"]) == 8 and all(c["pred"] for c in nb2["cells"])
    assert not set(ids) & {c["cell_id"] for c in nb2["cells"]}
    assert c2.get("/api/al/status").json()["cv"] is not None
    c3 = TestClient(create_app(str(bundle), str(db), str(PACKAGE_ROOT / "configs" / "taxonomy.yaml"),
                               active={"cold_start": 5, "batch": 8, "artifact_hide_sim": -1.0}))
    r2 = c3.get("/api/rare").json()                                   # threshold -1: everything looks like an artifact
    assert r2["total"] == 0 and r2["hidden"] > 0
    assert c3.get("/api/rare", params={"show_hidden": True}).json()["total"] == r2["hidden"]
    assert c3.get("/api/al/next").json()["cells"] == []               # ...so nothing is queued either
    assert c3.get("/api/al/status").json()["skipped"] > 0
    junk = l1[1]["cluster"]                                           # cluster triage removes its cells from the queue
    assert client.get("/api/al/status").json()["skipped_clusters"] == 0
    client.post(f"/api/cluster/{junk}/label", json={"label": "junk", "status": "junk"}, headers=H)
    assert client.get("/api/al/status").json()["skipped_clusters"] > 0
    nb3 = client.get("/api/al/next", params={"n": 50}).json()["cells"]
    assert nb3 and all(c["l1"] != junk for c in nb3)
    audit = client.app.state.store.query("SELECT reviewer FROM audit")
    assert audit and all(a["reviewer"] == "MF" for a in audit)
    assert np.isfinite(st["lower"])
    assert client.get("/api/slides").status_code == 404            # no slide tables yet
    return db


def _exercise_propagate_button(out, bundle, db, run):
    """"Update labels for all cells": the app starts `propagate` for its DB (a child process here: no SLURM) and
    serves the results on the slide and cluster pages once it finishes."""
    import time

    from fastapi.testclient import TestClient

    from cytocluster.cli import _propagate_launcher
    from cytocluster.config import PACKAGE_ROOT, load_config, propagate_dir

    cfg = load_config(None, run.overrides)
    launcher = {**_propagate_launcher(cfg, None, run.overrides), "submit": None}
    assert launcher["dir"] == str(propagate_dir(cfg)) == str(out / "propagate")
    tax = str(PACKAGE_ROOT / "configs" / "taxonomy.yaml")
    c = TestClient(create_app_with(bundle, db, tax, launcher))
    st = c.get("/api/propagate").json()
    assert st["available"] and st["state"] == "done" and st["last"]["n_cells"] > 0
    uid = c.get("/api/slides").json()["slides"][0]["slide_uid"]
    s = c.get(f"/api/slide/{uid}").json()
    assert abs(sum(r["frac"] for r in s["predicted"]["rows"]) - 1) < 1e-6 and isinstance(s["check"], list)
    l2 = s["composition"][0]["l2"]
    assert c.get(f"/api/cluster/{l2}").json()["predicted"]["n"] == int(
        (pd.read_parquet(out / "cluster" / "cells.parquet").l2 == l2).sum())
    before = st["last"]["finished"]
    st = c.post("/api/propagate", headers={"X-Reviewer": "MF"}).json()
    assert st["state"] in ("running", "done") and st["job"]["job"].startswith("local-")
    assert c.post("/api/propagate").json()["job"] == st["job"]      # no second run while one is active
    for _ in range(600):
        st = c.get("/api/propagate").json()
        if st["state"] not in ("pending", "running"):
            break
        time.sleep(0.5)
    assert st["state"] == "done", open(st["job"]["log"]).read()
    assert st["last"]["job"] == st["job"]["job"] and st["last"]["finished"] > before
    assert TestClient(create_app_with(bundle, db, tax, None)).get("/api/propagate").json()["available"] is False


def create_app_with(bundle, db, tax, launcher):
    from cytocluster.review.app import create_app

    return create_app(str(bundle), str(db), tax, propagate=launcher)


def _check_map_and_viewer(out, bundle, db, tax, uid, cid, run):
    """UMAP map, cell-only crops, Deep Zoom tiles and detection outlines."""
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from cytocluster.review.app import create_app

    run("review-map", "--jobs", "1", "-o", "review.map.n_random=20", "-o", "review.map.min_per_l2=2")
    m = pd.read_parquet(bundle / "map.parquet")
    held = set(pd.read_parquet(bundle / "heldout.parquet").cell_id)
    assert len(m) >= 20 and m.cell_id.is_unique and not held & set(m.cell_id)
    assert m[["x", "y"]].abs().max().max() <= 1 + 1e-6 and m.cx.notna().all()
    assert {"x3", "y3", "z3"} <= set(m.columns) and m[["x3", "y3", "z3"]].abs().max().max() <= 1 + 1e-6
    run("review-map", "--jobs", "1", "--only-3d")              # re-does the 3-D layout only; the 2-D one is kept
    m3 = pd.read_parquet(bundle / "map.parquet")
    assert m3.cell_id.equals(m.cell_id) and m3.x.equals(m.x) and m3.x3.notna().all()
    assert json.loads((bundle / "map.json").read_text())["three_d"]
    c = TestClient(create_app(str(bundle), str(db), tax, crops_dir=str(out / "crops"),
                              manifest_path=str(out / "manifest" / "manifest.parquet"), detect_dir=str(out / "detect")))
    body = c.get("/api/map").json()
    assert body["n"] == len(m) and len(body["x"]) == len(m) and set(body["ids"]) == set(m.cell_id)
    assert len(body["l2"]) == len(m) and body["meta"]["n"] == len(m)
    assert all(len(body[k]) == len(m) for k in ("x3", "y3", "z3"))
    assert set(c.get("/api/map/labels").json()) == {"cells", "clusters"}
    assert "slide_name" in body["smeta"] and all(len(v) == len(body["slides"]) for v in body["smeta"].values())
    from cytocluster.review.slides import SlideReader

    man = out / "manifest" / "manifest.parquet"
    sr = SlideReader(bundle, out / "crops", man, detect_dir=out / "detect")
    g = sr.outline(uid, cid)
    assert g is not None and g.area > 0 and sr.outline(uid, cid, grow=4).area > g.area and sr.outline(uid, "x_1") is None
    assert sr.context(cid, 100, 256) != SlideReader(bundle, out / "crops", man).context(cid, 100, 256)  # polygon vs ring
    plain = c.get(f"/img/{cid}.jpg").content
    for v in ("cell", "fit"):
        r = c.get(f"/img/{cid}.jpg", params={"view": v})
        assert r.status_code == 200 and r.content != plain
        assert Image.open(io.BytesIO(r.content)).size == Image.open(io.BytesIO(plain)).size
    w = c.get(f"/api/cell/{cid}/where").json()
    assert w["slide_uid"] == uid and w["tiles"] and "l2" not in w and "atypia_score" not in w
    top = w["max_level"]
    assert top == 11                                                # 2048 px slide
    t = c.get(f"/api/slide/{uid}/tiles/{top}/1_1.jpg")
    assert t.status_code == 200 and Image.open(io.BytesIO(t.content)).size == (512, 512)
    assert Image.open(io.BytesIO(c.get(f"/api/slide/{uid}/tiles/{top - 3}/0_0.jpg").content)).size == (256, 256)
    assert c.get(f"/api/slide/{uid}/tiles/{top}/4_0.jpg").status_code == 404
    assert c.get(f"/api/slide/{uid}/tiles/{top + 1}/0_0.jpg").status_code == 404
    pg = c.get(f"/api/slide/{uid}/polygons", params={"x0": 0, "y0": 0, "x1": 2048, "y1": 2048}).json()
    assert pg["available"] and pg["cells"] and all(len(p["p"]) >= 6 and p["p"].__len__() % 2 == 0 for p in pg["cells"])
    assert all("l2" in p for p in pg["cells"])
    one = c.get(f"/api/slide/{uid}/polygons", params={"cell": cid, "blind": True}).json()["cells"]
    assert [p["id"] for p in one] == [cid] and "l2" not in one[0]
    assert len(c.get(f"/api/slide/{uid}/polygons", params={"x0": 0, "y0": 0, "x1": 2048, "y1": 2048, "limit": 3}).json()["cells"]) == 3
    assert c.get("/vendor/openseadragon.min.js").status_code == 200 and c.get("/vendor/.hidden").status_code == 404
    assert c.get("/js/map.js").status_code == 200 and c.get("/js/index.html").status_code == 404


def _check_slides(out, bundle, db, run):
    """Slide-by-slide review: tables, thumbnails, composition, any-cell crops, WSI context, slide AL, merge."""
    import shutil
    import sqlite3

    from fastapi.testclient import TestClient

    from cytocluster.config import PACKAGE_ROOT
    from cytocluster.review.app import create_app
    from cytocluster.review.merge import merge_db

    run("review-slides", "--workers", "2", "--thumb-px", "256")
    sl = pd.read_parquet(bundle / "slides.parquet")
    assert len(sl) == 2 and sl.n_cells.sum() == len(pd.read_parquet(out / "cluster" / "cells.parquet"))
    assert (sl.width == 2048).all() and (bundle / "slides" / f"{sl.slide_uid[0]}.jpg").exists()
    tax = str(PACKAGE_ROOT / "configs" / "taxonomy.yaml")
    db2 = out / "review" / "second.sqlite"
    c = TestClient(create_app(str(bundle), str(db2), tax, active={"cold_start": 5},
                              crops_dir=str(out / "crops"), manifest_path=str(out / "manifest" / "manifest.parquet")))
    H = {"X-Reviewer": "PATH"}
    uid = c.get("/api/slides").json()["slides"][0]["slide_uid"]
    s = c.get(f"/api/slide/{uid}").json()
    assert s["composition"] and abs(sum(r["frac"] for r in s["composition"]) - 1) < 1e-6 and s["al_pool"] > 0
    assert c.get("/api/slide/nope").status_code == 404
    assert c.get(f"/api/slide/{uid}/thumb.jpg").headers["content-type"] == "image/jpeg"
    l2 = s["composition"][0]["l2"]
    cells = c.get(f"/api/slide/{uid}/cells", params={"l2": l2, "n": 500}).json()["cells"]
    assert cells and all(x["l2"] == l2 and x["cell_id"].startswith(uid) for x in cells)
    pts = c.get(f"/api/slide/{uid}/points", params={"l2": l2}).json()["points"]
    assert len(pts) == len(cells) and all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pts)
    b2 = out / "bundle_small"                                        # crops outside the bundle come from the store
    shutil.copytree(bundle, b2)
    ci = pd.read_parquet(bundle / "crop_index.parquet")
    ci.head(1).to_parquet(b2 / "crop_index.parquet")
    t = next(x["cell_id"] for x in cells if x["cell_id"] != ci.cell_id.iat[0])
    cs = TestClient(create_app(str(b2), str(out / "review" / "x.sqlite"), tax, crops_dir=str(out / "crops")))
    assert cs.get(f"/img/{t}.jpg").content == c.get(f"/img/{t}.jpg").content
    assert TestClient(create_app(str(b2), str(out / "review" / "x.sqlite"), tax)).get(f"/img/{t}.jpg").status_code == 404
    ctx = c.get(f"/api/cell/{cells[0]['cell_id']}/context.jpg", params={"fov": 100, "px": 256})
    assert ctx.status_code == 200 and ctx.headers["content-type"] == "image/jpeg"
    info = c.get(f"/api/cell/{cells[0]['cell_id']}/info").json()
    assert info["slide_uid"] == uid and 0 <= info["x"] <= 1
    assert c.get("/api/cell/nope_1/context.jpg").status_code == 404
    _check_map_and_viewer(out, bundle, db2, tax, uid, cells[0]["cell_id"], run)
    al = c.get("/api/al/next", params={"slide": uid, "n": 4}).json()["cells"]
    assert al and all(x["cell_id"].startswith(uid + "_") for x in al)
    assert c.post(f"/api/slide/{uid}/review", json={"status": "reviewed", "impression": "NILM"}, headers=H).json()["ok"]
    assert [x["status"] for x in c.get("/api/slides").json()["slides"] if x["slide_uid"] == uid] == ["reviewed"]
    assert c.get("/api/progress").json()["slides_reviewed"] == 1
    c.post(f"/api/cell/{al[0]['cell_id']}/label", json={"label": "rbc", "context": "slide"}, headers=H)
    n = lambda t: sqlite3.connect(db).execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: E731
    held0 = pd.read_parquet(bundle / "heldout.parquet").cell_id.iloc[0]
    c.post(f"/api/heldout/{held0}", json={"label": "rbc"}, headers=H)
    before = n("cell_label")
    added = merge_db(db2, db)
    assert added["cell_label"] == 1 and added["slide_review"] == 1 and n("cell_label") == before + 1
    assert added["heldout_label"] == 1 and added["heldout_cell"] == 0 and n("heldout_cell") == 6
    assert set(merge_db(db2, db).values()) == {0}                   # idempotent
