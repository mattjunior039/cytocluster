import io

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cytocluster.review.cellmap import embed, embed_2d, select_cells, take_rows
from cytocluster.review.imaging import cell_only


def _cells():
    rng = np.random.default_rng(0)
    n = 400
    l2 = np.where(np.arange(n) < 5, "1.9", rng.choice(["0.0", "0.1", "1.0"], n))
    return pd.DataFrame({"cell_id": [f"s{i % 4}_{i}" for i in range(n)], "slide_uid": [f"s{i % 4}" for i in range(n)],
                         "l1": [x.split(".")[0] for x in l2], "l2": l2})


def test_select_cells_keeps_bundle_floors_small_clusters_and_skips_heldout():
    cells = _cells()
    bundle = set(cells.cell_id[10:20])
    held = set(cells.cell_id[[1, 30]])
    pos, src = select_cells(cells, bundle, held, n_random=40, min_per_l2=4, seed=0)
    ids = set(cells.cell_id.iloc[pos])
    assert np.all(np.diff(pos) > 0) and len(pos) == len(src)
    assert bundle <= ids and not held & ids
    assert (src == 0).sum() == len(bundle) and 30 <= (src == 1).sum() <= 40
    assert (cells.l2.iloc[pos] == "1.9").sum() == 4                 # 5 cells, 1 held out: all the rest kept
    pos2, _ = select_cells(cells, bundle, held, n_random=40, min_per_l2=4, seed=0)
    assert np.array_equal(pos, pos2)


def test_embed_2d_is_scaled_and_handles_tiny_inputs():
    X = np.random.default_rng(1).normal(size=(60, 8)).astype(np.float32)
    Y = embed_2d(X, n_neighbors=10, min_dist=0.1, seed=0, n_jobs=1)
    assert Y.shape == (60, 2) and np.abs(Y).max() <= 1 + 1e-6
    assert embed_2d(X[:2], 10, 0.1, 0, 1).shape == (2, 2)
    Y3 = embed(X, 3, n_neighbors=10, min_dist=0.1, seed=0, n_jobs=1)
    assert Y3.shape == (60, 3) and np.isclose(np.abs(Y3).max(), 1) and Y3.std(0).min() > 0.05
    assert embed(X[:3], 3, 10).shape == (3, 3)


def _png(im, fmt):
    b = io.BytesIO()
    im.save(b, format=fmt)
    return b.getvalue()


def test_cell_only_blanks_outside_the_mask_and_fit_fills_the_image():
    im = Image.new("RGB", (100, 100), (120, 40, 160))
    m = Image.new("L", (100, 100), 0)
    ImageDraw.Draw(m).ellipse((40, 40, 60, 60), fill=255)
    out = np.asarray(Image.open(io.BytesIO(cell_only(_png(im, "JPEG"), _png(m, "PNG"), dilate_px=2))))
    assert out.shape == (100, 100, 3)
    assert out[5, 5].min() > 240 and out[50, 50, 2] > 130 and out[50, 50, 1] < 70
    fit = np.asarray(Image.open(io.BytesIO(cell_only(_png(im, "JPEG"), _png(m, "PNG"), dilate_px=2, fit=True))))
    assert fit.shape == (100, 100, 3) and fit[50, 30, 1] < 70      # the cell now spans most of the image
    assert fit[2, 2].min() > 240


def test_take_rows_matches_fancy_indexing_on_memmaps(tmp_path):
    Z = np.random.default_rng(2).normal(size=(1000, 7)).astype(np.float16)
    np.save(tmp_path / "Z.npy", Z)
    mm = np.load(tmp_path / "Z.npy", mmap_mode="r")
    pos = np.array([0, 3, 4, 63, 64, 500, 999])
    for p in (pos, pos[:0], pos[-1:]):
        assert np.array_equal(take_rows(mm, p, block=64), Z[p].astype(np.float32))
    assert np.array_equal(take_rows(Z, pos), Z[pos].astype(np.float32))
