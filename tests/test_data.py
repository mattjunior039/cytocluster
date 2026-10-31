import json
import tarfile

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from cytocluster.config import load_config
from cytocluster.review.stats import n_for_lower_bound, purity_decision, wilson_interval


def test_config_overrides(tmp_path):
    cfg = load_config(None, [f"paths.root={tmp_path}", "run.tag=x", "cluster.l1_k=7"])
    assert cfg.paths.outputs == f"{tmp_path}/cytocluster/outputs/x"
    assert cfg.cluster.l1_k == 7
    from cytocluster.config import outputs_dir, review_db

    assert review_db(cfg).endswith("outputs/x/review/review.sqlite")
    v = load_config(None, [f"paths.root={tmp_path}", "run.tag=x", "run.variant=uni"])
    assert review_db(v).endswith("outputs/x/variants/uni/review/review.sqlite")
    assert outputs_dir(v, "embed", create=False) == outputs_dir(cfg, "embed", create=False)


def test_wilson_and_purity_rule():
    lo, hi = wilson_interval(30, 30)
    assert 0.88 < lo < 0.9 and hi == pytest.approx(1.0)
    assert purity_decision(29, 30, 0.80, 0.60) == "accept"
    assert purity_decision(27, 30, 0.80, 0.60) == "more"
    assert purity_decision(10, 30, 0.80, 0.60) == "split"
    assert wilson_interval(0, 0) == (0.0, 1.0)
    n = n_for_lower_bound(0.97, 0.80)
    assert n is not None and n <= 30


# ------------------------------------------------------------------ io
def test_public_name_parsing():
    from cytocluster.io.public import parse_name

    r = parse_name("RIVA_LSIL_HSIL_12_3_a1_k2.png")
    assert r["source"] == "riva" and r["label_raw"] == "lsil" and r["group"] == "12_3"
    s = parse_name("SIPaKMeD_Koilocytotic_012_cyt03.png")
    assert s["source"] == "sipakmed" and s["label_raw"] == "koilocytotic" and s["group"] == "012"
    h = parse_name("Herlev_superficiel_squameous_153958396-153958427-001_train.png")
    assert h["source"] == "herlev" and h["label_raw"] == "superficial_squameous" and h["split"] == "train"
    o = parse_name("Honduras_ASC-US_1234__tx10_ty20_cell005_c0.87.png")
    assert o["source"] == "honduras" and o["label_raw"] == "asc_us" and o["model_conf"] == pytest.approx(0.87)
    assert parse_name("readme.txt") is None


def test_index_public(tmp_path):
    from cytocluster.io.public import index_public

    for n in ["SIPaKMeD_Dyskeratotic_001_cyt01.png", "SIPaKMeD_Parabasal_002_cyt01.png", "junk.png"]:
        (tmp_path / n).write_bytes(b"x")
    df = index_public(tmp_path)
    assert sorted(df.label_raw) == ["dyskeratotic", "parabasal"]


def test_geojson_and_harmonise(tmp_path):
    import yaml

    from cytocluster.io.labels import harmonise, load_label_dirs

    feats = [{"type": "Feature", "geometry": box(100, 100, 140, 140).__geo_interface__,
              "properties": {"classification": {"name": "Atypical"}}},
             {"type": "Feature", "geometry": box(0, 0, 5000, 5000).__geo_interface__,
              "properties": {"classification": {"name": "Benign"}}}]
    (tmp_path / "slideA.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    df = load_label_dirs([str(tmp_path)], "geojson", mpp=0.25)
    assert len(df) == 2 and df.slide_name.iloc[0] == "slideA"
    assert df.is_region.tolist() == [False, True]          # 1250 µm square is a region, not a cell
    tax = yaml.safe_load(open("configs/taxonomy.yaml"))
    lab = harmonise(df, tax, "geojson")
    assert lab.notna().any()


def test_manifest_dedupe_and_pseudonyms(tmp_path):
    from cytocluster.io.slides import build_manifest

    d = tmp_path / "slides"
    (d / "mnt").mkdir(parents=True)
    (d / "a.svs").write_bytes(b"A" * 5000)
    (d / "b.svs").write_bytes(b"B" * 5000)
    (d / "a_copy.svs").write_bytes(b"A" * 5000)          # byte-identical duplicate
    (d / "mnt" / "c.svs").write_bytes(b"C" * 10)          # excluded by glob
    key = tmp_path / "secure" / "key.csv"
    m = build_manifest([str(d)], ["*/mnt/*"], str(key), with_metadata=False)
    assert len(m) == 2 and set(m.slide_name) <= {"a", "a_copy", "b"}
    assert m.slide_uid.str.match(r"^S[0-9a-f]{8}$").all()
    assert (key.stat().st_mode & 0o777) == 0o600
    m2 = build_manifest([str(d)], ["*/mnt/*"], str(key), with_metadata=False)
    assert dict(zip(m.slide_name, m.slide_uid)) == dict(zip(m2.slide_name, m2.slide_uid))  # stable


# ------------------------------------------------------------------ geometry / detection
def test_polygon_nms():
    from cytocluster.detect.geometry import polygon_nms

    polys = [box(0, 0, 10, 10), box(1, 1, 11, 11), box(50, 50, 60, 60), box(2, 2, 5, 5)]
    keep = set(polygon_nms(polys, np.array([0.9, 0.8, 0.7, 0.5]), 0.3).tolist())
    assert keep == {0, 2}                                # 1 by IoU, 3 by containment


def test_mask_to_polygon():
    from cytocluster.detect.geometry import instance_masks_to_polygons

    lab = np.zeros((50, 50), int)
    lab[5:20, 5:20] = 1
    lab[30:45, 30:40] = 2
    polys = instance_masks_to_polygons(lab)
    assert len(polys) == 2
    assert abs(polys[0][1].area - 225) < 40


def test_detect_slide_and_eval(synthetic, cfg):
    from conftest import ThresholdBackend

    from cytocluster.detect.evaluate import evaluate_slide
    from cytocluster.detect.run import detect_slide

    slide, truth = synthetic
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg)
    # every synthetic cell found exactly once despite tile overlap
    assert abs(len(cells) - len(truth)) <= 3
    assert cells.cell_id.is_unique
    gt = pd.DataFrame({"wkt": [Polygon(np.c_[c["cx"] + c["r"] * np.cos(t), c["cy"] + c["r"] * np.sin(t)]).wkt
                               for c in truth for t in [np.linspace(0, 2 * np.pi, 40)]]})
    res = evaluate_slide(cells, gt)
    assert res["recall@0.5"] > 0.85 and res["centroid_recall"] > 0.9


def test_max_tiles_samples_whole_slide(synthetic, cfg):
    from conftest import ThresholdBackend

    from cytocluster.detect.run import detect_slide, detection_tiles

    slide, _ = synthetic
    d = cfg.detect
    tiles = detection_tiles(slide, None, cfg.qc.thumb_mpp, d.tile_px, d.overlap_px, d.target_mpp)
    n = max(1, len(tiles) // 3)
    if n == len(tiles):
        pytest.skip("synthetic slide too small")
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg, max_tiles=n)
    raster_limit = tiles.iloc[:n].y0.max() + d.tile_px * d.target_mpp / slide.mpp
    # a random sample must reach beyond the first raster rows
    assert len(cells) and cells.cy.max() > raster_limit


# ------------------------------------------------------------------ crops + morph
def test_crop_store_roundtrip(synthetic, cfg, tmp_path):
    from conftest import ThresholdBackend

    from cytocluster.detect.run import detect_slide
    from cytocluster.morph.features import FEATURES, features_for_index
    from cytocluster.store.crops import CropReader, write_slide_crops

    slide, _ = synthetic
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg).head(30)
    cells.loc[cells.index[0], "is_group"] = True
    idx = write_slide_crops(slide, cells, tmp_path / "crops", cfg, prefix="Stest0001")
    assert len(idx) == 30 and idx.shard.nunique() == 2      # shard_size=25
    for shard in idx.shard.unique():                         # valid tar files
        with tarfile.open(tmp_path / "crops" / shard) as tf:
            assert len(tf.getnames()) >= 25 or shard.endswith("1.tar")
    rd = CropReader(idx)
    r = idx.iloc[0]
    img = rd.get(r, "jpg")
    assert img.shape == (cfg.crops.out_px, cfg.crops.out_px, 3)
    m = rd.get(r, "mask.png")
    assert m.shape == img.shape[:2] and m.max() > 0 and m[m.shape[0] // 2, m.shape[1] // 2] > 0
    assert rd.get(r, "ctx.jpg") is not None
    feats = features_for_index(rd, idx.head(10), float(idx.crop_mpp.iloc[0]))
    assert list(feats.columns) == ["cell_id", *FEATURES]
    assert (feats.cell_area_um2 > 100).all() and feats.nc_ratio.between(0, 1).all()
    # bounded handle cache: alternating shards with max_open=1 must still read correctly and keep 1 open
    import pickle

    rd1 = pickle.loads(pickle.dumps(CropReader(idx, max_open=1)))
    a, b = idx.iloc[0], idx.iloc[-1]
    assert rd1.max_open == 1 and a.shard != b.shard
    for r in (a, b, a, b):
        assert np.array_equal(rd1.get(r, "jpg"), rd.get(r, "jpg"))
        assert len(rd1._fh) == 1
    rd1.close()
    rd.close()


def test_morph_separates_types(synthetic, cfg, tmp_path):
    """Type B (small cell, big nucleus) must have a higher N/C ratio than type A."""
    from conftest import ThresholdBackend

    from cytocluster.detect.run import detect_slide
    from cytocluster.morph.features import features_for_index
    from cytocluster.store.crops import CropReader, write_slide_crops

    slide, _ = synthetic
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg)
    idx = write_slide_crops(slide, cells, tmp_path / "c", cfg, prefix="S")
    f = features_for_index(CropReader(idx), idx, float(idx.crop_mpp.iloc[0])).merge(cells[["cell_id", "area_um2"]])
    big = f.area_um2 > f.area_um2.median()
    assert f.loc[~big, "nc_ratio"].median() > 2 * f.loc[big, "nc_ratio"].median()


def test_slide_status(tmp_path):
    from cytocluster.io.slides import attach_slide_status

    man = pd.DataFrame({"slide_uid": ["S1", "S2", "S3"], "slide_name": ["123456_", "654321_", "1"]})
    assert (attach_slide_status(man, None).slide_status == "unknown").all()
    csv = tmp_path / "status.csv"
    csv.write_text("slide_name,status\n123456,Positive\n1_,negative\n")
    out = attach_slide_status(man, str(csv))
    assert out.slide_status.tolist() == ["positive", "unknown", "negative"]


def test_positive_enrichment():
    from cytocluster.cluster.report import report_cards

    cells = pd.DataFrame({
        "slide_uid": ["a"] * 6 + ["b"] * 6,
        "slide_status": ["positive"] * 6 + ["unknown"] * 6,
        "l1": ["x"] * 5 + ["y"] + ["y"] * 6,
    })
    cards = report_cards(cells, "l1").set_index("cluster")
    assert cards.loc["x", "frac_positive_slides"] == 1.0 and cards.loc["x", "positive_enrichment"] == 2.0
    assert cards.loc["y", "positive_enrichment"] < 1
    assert "positive_enrichment" not in report_cards(cells.drop(columns="slide_status"), "l1")


def test_attach_slide_uids_name_variants():
    from cytocluster.io.labels import attach_slide_uids

    man = pd.DataFrame({"slide_name": ["123456_", "654321", "777"], "slide_uid": ["Sa", "Sb", "Sc"]})
    lab = pd.DataFrame({"slide_name": ["123456_", "123456", "mul_NCseg_654321_", "vari_123456_", "x_999_", "777_123456"]})
    got = attach_slide_uids(lab, man).slide_uid
    # last name matches two slides -> ambiguous -> unmatched
    assert got[:4].tolist() == ["Sa", "Sa", "Sb", "Sa"] and got[4:].isna().all()


def test_atomic_write_text_concurrent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from cytocluster.utils.common import atomic_write_text

    p = tmp_path / "m.yaml"
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: atomic_write_text(f"v{i}", p), range(64)))
    assert p.read_text().startswith("v") and not list(tmp_path.glob("*.tmp"))


def test_openslide_corrupt_tile_fallback(monkeypatch):
    openslide = pytest.importorskip("openslide")
    from cytocluster.io.slides import OpenSlideWSI

    class FakeHandle:
        def __init__(self):
            self.broken = False

        def read_region(self, loc, level, size):
            if self.broken or level == 1:
                self.broken = True  # sticky, like OpenSlide
                raise openslide.OpenSlideError("Not a JPEG file")
            from PIL import Image

            return Image.new("RGBA", size, (10, 20, 30, 255))

    s = OpenSlideWSI.__new__(OpenSlideWSI)
    s.path, s.read_errors, s.level_downsamples = "x.svs", 0, (1.0, 4.0)
    import threading

    s._lock = threading.Lock()
    s._s = FakeHandle()
    monkeypatch.setattr(openslide, "OpenSlide", lambda p: FakeHandle())  # reopen gives a fresh handle
    out = s.read_level0(0, 0, 8, 8, level=1)
    assert out.shape == (8, 8, 3) and (out[0, 0] == [10, 20, 30]).all() and s.read_errors == 1
    assert (s.read_level0(0, 0, 4, 4, level=0)[0, 0] == [10, 20, 30]).all()


def test_render_overlay(tmp_path):
    from cytocluster.detect.evaluate import render_overlay

    class S:
        def read_level0(self, x, y, w, h, level=0):
            return np.full((h, w, 3), 100, np.uint8)

    gt = pd.DataFrame({"cx": [300.0, 320.0], "cy": [300.0, 330.0],
                       "wkt": ["POLYGON((250 250,350 250,350 350,250 350,250 250))",
                               "POLYGON((280 300,360 300,360 360,280 360,280 300))"]})
    pred = pd.DataFrame({"wkt": ["POLYGON((255 255,345 255,345 345,255 345,255 255))"]})
    render_overlay(S(), pred, gt, tmp_path / "o.png", size0=512)
    from PIL import Image

    a = np.asarray(Image.open(tmp_path / "o.png"))
    assert a.shape == (256, 256, 3) and (a[..., 0] == 230).any() and (a[..., 1] == 200).any()


def test_evaluate_slide_box_gt():
    from cytocluster.detect.evaluate import evaluate_slide

    gt = pd.DataFrame({"wkt": ["POLYGON((0 0,100 0,100 100,0 100,0 0))"]})
    # a diamond inscribed in the box: polygon IoU 0.5, box IoU 1.0
    pred = pd.DataFrame({"wkt": ["POLYGON((50 0,100 50,50 100,0 50,50 0))"]})
    r = evaluate_slide(pred, gt, iou_thrs=(0.7,))
    assert r["box_iou"] and r["recall@0.7"] == 1.0
    assert evaluate_slide(pred, gt, iou_thrs=(0.7,), box_mode="poly")["recall@0.7"] == 0.0


def test_sample_public_keeps_columns():
    from cytocluster.eval.bench import sample_public

    df = pd.DataFrame({"source": ["a"] * 5 + ["b"] * 3, "label_raw": list("xxyyy") + list("zzz"), "path": range(8)})
    s = sample_public(df, 2, ["a", "b"])
    assert {"source", "label_raw", "path"} <= set(s.columns)
    assert s.groupby(["source", "label_raw"]).size().to_dict() == {("a", "x"): 2, ("a", "y"): 2, ("b", "z"): 2}


def test_run_bench_end_to_end(tmp_path, monkeypatch):
    import torch
    from PIL import Image

    import cytocluster.eval.bench as B
    from cytocluster.config import load_config
    from cytocluster.encoders.registry import REGISTRY, GlobalOnly

    rng = np.random.default_rng(0)
    rows = []
    for c, col in enumerate([(200, 50, 50), (50, 200, 50), (50, 50, 200)]):
        for i in range(30):
            a = np.clip(np.array(col) + rng.normal(0, 20, (64, 64, 3)), 0, 255).astype(np.uint8)
            p = tmp_path / f"{c}_{i}.png"
            Image.fromarray(a).save(p)
            rows.append({"path": str(p), "label": f"c{c}", "group": f"g{i % 5}"})
    sets = {"toy": pd.DataFrame(rows)}

    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x.mean((2, 3))

    monkeypatch.setattr(B, "build_encoder", lambda name, cfg=None: (GlobalOnly(Tiny()), REGISTRY["resnet50"]))
    cfg = load_config(None, ["run.num_workers=0", "encoders.tta=none", "embed.fp16=false", "embed.batch_size=16",
                             "bench.knn_k=[5,20]", "bench.cluster_k=[3,16]"])
    res = B.run_bench(cfg, sets, ["tiny"], "cpu", str(tmp_path / "out"))
    assert {"knn20_bacc", "lin_bacc", "k16_nmi"} <= set(res.columns)
    rank = pd.read_csv(tmp_path / "out" / "bench_ranking.csv")
    assert len(rank) and rank.score.iloc[0] > 0.8


def test_cap_small_cells():
    from cytocluster.store.crops import cap_small_cells

    cells = pd.DataFrame({"cell_id": range(100), "is_small": [True] * 80 + [False] * 20})
    out = cap_small_cells(cells, 10, seed="a")
    assert len(out) == 30 and (~out.is_small).sum() == 20
    assert out.cell_id.tolist() == cap_small_cells(cells, 10, seed="a").cell_id.tolist()
    assert len(cap_small_cells(cells, None)) == 100


def test_quality_features():
    """Blur lowers focus_lapvar; a faint 'cell' on empty glass has low edge_contrast."""
    from scipy import ndimage as ndi

    from cytocluster.morph.features import cell_features

    rng = np.random.default_rng(0)
    h = 160
    yy, xx = np.mgrid[:h, :h]
    mask = ((yy - 80) ** 2 + (xx - 80) ** 2 <= 40 ** 2).astype(np.uint8)
    nuc = (yy - 80) ** 2 + (xx - 80) ** 2 <= 10 ** 2
    img = np.full((h, h, 3), 235, np.float32)
    img[mask > 0] = (200, 150, 170)
    img[nuc] = (70, 50, 120)
    img += rng.normal(0, 6, img.shape)
    sharp = np.clip(img, 0, 255).astype(np.uint8)
    blur = np.clip(ndi.gaussian_filter(img, (3, 3, 0)), 0, 255).astype(np.uint8)
    faint = np.clip(np.full((h, h, 3), 235, np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    fs, fb, ff = (cell_features(x, mask, 0.29) for x in (sharp, blur, faint))
    assert fs["focus_lapvar"] > 3 * fb["focus_lapvar"]
    assert fs["edge_contrast"] > 0.3 and abs(ff["edge_contrast"]) < 0.05
    assert fs["bg_od"] < 0.3


def test_features_parallel_matches_serial(synthetic, cfg, tmp_path):
    from conftest import ThresholdBackend

    from cytocluster.detect.run import detect_slide
    from cytocluster.morph.features import features_for_index, features_parallel
    from cytocluster.store.crops import CropReader, write_slide_crops

    slide, _ = synthetic
    cfg.crops.shard_size = 8
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg)
    idx = write_slide_crops(slide, cells, tmp_path / "c", cfg, prefix="S").sample(frac=1.0, random_state=1)
    mpp = float(idx.crop_mpp.iloc[0])
    a = features_for_index(CropReader(idx), idx, mpp)
    b = features_parallel(idx, mpp, workers=2)
    assert idx.shard.nunique() > 1 and b.cell_id.tolist() == idx.cell_id.tolist()
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b, check_dtype=False)
