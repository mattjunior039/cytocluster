"""Shared synthetic fixtures: a fake whole slide with two cell phenotypes, a threshold "detector", configs."""

from __future__ import annotations

import os

import numpy as np
import pytest
from shapely.geometry import Polygon

from cytocluster.config import load_config
from cytocluster.detect.backends import Detection
from cytocluster.io.slides import ArraySlide

CYTOFM = next((p for p in [
    os.environ.get("CYTOFM_WEIGHTS", ""),
    os.path.expanduser("~/Downloads/cytofm_weights.pth"),
    "/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/Pipeline_New/models/cytofm/cytofm_weights.pth",
] if p and os.path.exists(p)), None)


def make_slide_image(size: int = 3072, n_cells: int = 70, seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """White background; type A = large pink cell, small dark nucleus; type B = small blue cell, big nucleus."""
    from skimage.draw import disk, ellipse

    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 245, np.uint8)
    cells = []
    taken = np.zeros((size, size), bool)
    tries = 0
    while len(cells) < n_cells and tries < 5000:
        tries += 1
        t = "A" if rng.random() < 0.5 else "B"
        r = rng.uniform(70, 90) if t == "A" else rng.uniform(35, 45)
        cy, cx = rng.uniform(120, size - 120, 2)
        rr, cc = ellipse(cy, cx, r, r * rng.uniform(0.8, 1.0), shape=taken.shape, rotation=rng.uniform(0, np.pi))
        if taken[rr, cc].any():
            continue
        yy, xx = disk((cy, cx), r + 25, shape=taken.shape)
        taken[yy, xx] = True
        col = np.array([235, 160, 170]) if t == "A" else np.array([120, 160, 215])
        img[rr, cc] = np.clip(col + rng.normal(0, 6, (len(rr), 3)), 0, 255).astype(np.uint8)
        nr = r * (0.18 if t == "A" else 0.55)
        rr, cc = disk((cy, cx), nr, shape=taken.shape)
        img[rr, cc] = np.clip(np.array([60, 40, 110]) + rng.normal(0, 8, (len(rr), 3)), 0, 255).astype(np.uint8)
        cells.append({"type": t, "cx": cx, "cy": cy, "r": r})
    return img, cells


class ThresholdBackend:
    """Detector stand-in: foreground connected components -> polygons (tile px)."""

    name = "thresh"

    def __call__(self, tiles):
        from skimage.measure import find_contours, label, regionprops

        out = []
        for t in tiles:
            fg = t.astype(int).sum(-1) < 650
            dets = []
            for rp in regionprops(label(fg)):
                if rp.area < 200:
                    continue
                sub = np.pad(rp.image, 1)
                c = max(find_contours(sub.astype(float), 0.5), key=len)
                y0, x0 = rp.bbox[0] - 1, rp.bbox[1] - 1
                p = Polygon([(x + x0, y + y0) for y, x in c[::3]])
                if p.is_valid and p.area > 0:
                    dets.append(Detection(p, 0.9, "cell", self.name))
            out.append(dets)
        return out


@pytest.fixture(scope="session")
def synthetic():
    img, cells = make_slide_image()
    return ArraySlide(img, mpp=0.25), cells


@pytest.fixture
def cfg(tmp_path):
    return load_config(None, [
        f"paths.root={tmp_path}", f"paths.project={tmp_path}/proj", "run.tag=test", "run.num_workers=0",
        "run.device=cpu", "detect.tile_px=512", "detect.overlap_px=200", "detect.batch_size=4",
        "crops.shard_size=25", "embed.batch_size=16", "embed.fp16=false",
        "cluster.subsample=100000", "cluster.bootstrap=3", "cluster.min_cluster_size=5", "cluster.l2_min_cells=40",
        "cluster.knn=10", "cluster.l1_method=kmeans", "cluster.l1_k=2", "cluster.l2_resolutions=[0.5,1.0]",
        "rare.min_l1_size=10", "rare.knn=5", "rare.top_frac=0.05",
        "review.exemplars_typical=4", "review.exemplars_boundary=2", "ssl.n_local=2", "ssl.batch_size=2",
    ])


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 1, (4, 32)) * 4
    y = np.repeat(np.arange(4), 150)
    X = centers[y] + rng.normal(0, 1, (len(y), 32))
    return X.astype(np.float32), y

