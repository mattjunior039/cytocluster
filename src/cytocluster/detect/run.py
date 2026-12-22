"""Whole-slide cell detection: overlapping tiles over foreground -> backends -> level-0 polygons -> NMS -> table."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from shapely.affinity import affine_transform

from cytocluster.detect.geometry import polygon_nms
from cytocluster.io.slides import SlideBase
from cytocluster.qc.tissue import foreground_mask

log = logging.getLogger(__name__)


def detection_tiles(slide: SlideBase, fg: np.ndarray | None, thumb_mpp: float, tile_px: int, overlap_px: int,
                    target_mpp: float, min_fg: float = 0.0) -> pd.DataFrame:
    """Overlapping tile grid (level-0 coords) restricted to foreground. With ``min_fg=0`` any stained thumbnail
    pixel keeps the tile: cytology is sparse and isolated cells are often the interesting ones."""
    if fg is None:
        fg = foreground_mask(slide.thumbnail(thumb_mpp), open_iter=0)
    W0, H0 = slide.dimensions
    f = target_mpp / slide.mpp  # level0 px per tile px
    size0 = tile_px * f
    stride0 = (tile_px - overlap_px) * f
    s = slide.mpp / thumb_mpp
    rows = []
    for y in np.arange(0, max(H0 - overlap_px * f, 1), stride0):
        for x in np.arange(0, max(W0 - overlap_px * f, 1), stride0):
            patch = fg[int(y * s): int(np.ceil((y + size0) * s)), int(x * s): int(np.ceil((x + size0) * s))]
            if patch.size and patch.any() and patch.mean() >= min_fg:
                rows.append((float(x), float(y)))
    return pd.DataFrame(rows, columns=["x0", "y0"])


def detect_slide(slide: SlideBase, slide_uid: str, backends: list, cfg, fg: np.ndarray | None = None,
                 max_tiles: int | None = None, tiles: pd.DataFrame | None = None) -> pd.DataFrame:
    d = cfg.detect
    if tiles is None:
        tiles = detection_tiles(slide, fg, cfg.qc.thumb_mpp, d.tile_px, d.overlap_px, d.target_mpp,
                                float(d.get("min_tile_fg", 0.0)))
    if max_tiles and len(tiles) > max_tiles:
        # random spread over the slide; the first N in raster order would all sit on the (mostly empty) top edge
        tiles = tiles.sample(n=max_tiles, random_state=0).sort_values(["y0", "x0"]).reset_index(drop=True)
    f = d.target_mpp / slide.mpp
    tile_um = d.tile_px * d.target_mpp
    W0, H0 = slide.dimensions
    edge = 2.0  # tile px
    polys, scores, classes, srcs, prio, trunc = [], [], [], [], [], []
    bs = int(d.batch_size)
    for b in range(0, len(tiles), bs):
        chunk = tiles.iloc[b: b + bs]
        imgs = [slide.read_region_mpp(r.x0, r.y0, tile_um, tile_um, d.target_mpp) for r in chunk.itertuples()]
        for k, be in enumerate(backends):
            per_tile = be(imgs)
            for r, dets in zip(chunk.itertuples(), per_tile):
                # cut by an interior tile edge (slide borders don't count): a fragment of a cell that the
                # neighbouring overlapping tile sees whole, so it must lose NMS to the whole version
                lo_x, lo_y = r.x0 > 0, r.y0 > 0
                hi_x, hi_y = r.x0 + d.tile_px * f < W0 - 1, r.y0 + d.tile_px * f < H0 - 1
                for det in dets:
                    bx0, by0, bx1, by1 = det.poly.bounds
                    trunc.append(bool((lo_x and bx0 <= edge) or (lo_y and by0 <= edge)
                                      or (hi_x and bx1 >= d.tile_px - edge) or (hi_y and by1 >= d.tile_px - edge)))
                    # tile px -> level0 px
                    polys.append(affine_transform(det.poly, [f, 0, 0, f, r.x0, r.y0]))
                    scores.append(det.score)
                    classes.append(det.cls)
                    srcs.append(det.backend)
                    prio.append(len(backends) - k)
        if b // bs % 50 == 0:
            log.info("%s: %d/%d tiles, %d raw detections", slide_uid, b + len(chunk), len(tiles), len(polys))
    if not polys:
        return pd.DataFrame()
    mpp2 = slide.mpp ** 2
    areas_um = np.array([p.area for p in polys]) * mpp2
    ok = (areas_um >= d.min_area_um2) & (areas_um <= d.max_area_um2)
    idx = np.flatnonzero(ok)
    # priority: backend order dominates, then whole-over-truncated, then score
    priority = np.array(prio, float) + 0.5 * ~np.array(trunc)
    keep = idx[polygon_nms([polys[i] for i in idx], np.array(scores)[idx], d.dedupe_iou,
                           priority=priority[idx])]
    rows = []
    for n, i in enumerate(keep):
        p = polys[i]
        x0, y0, x1, y1 = p.bounds
        c = p.centroid
        rows.append({
            "cell_id": f"{slide_uid}_{n:07d}",
            "slide_uid": slide_uid,
            "cx": c.x, "cy": c.y, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "area_um2": areas_um[i],
            "score": scores[i],
            "det_class": classes[i],
            "backend": srcs[i],
            "truncated": trunc[i],
            "wkt": p.wkt,
        })
    df = pd.DataFrame(rows)
    df["is_group"] = df.area_um2 >= d.group_area_um2
    df["is_small"] = df.area_um2 <= d.small_area_um2
    df["mpp"] = slide.mpp
    return df
