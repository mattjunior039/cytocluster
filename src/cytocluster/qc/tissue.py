"""Slide-level QC: foreground (cellularity) mask, tile grid and per-tile focus scores.

Pap smears (ThinPrep/SurePath/conventional) are sparse: Otsu on whole-slide saturation over-segments
background, so the foreground test combines saturation and darkness with a fixed floor.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from cytocluster.io.slides import SlideBase


def foreground_mask(thumb: np.ndarray, sat_min: float = 0.07, dark_max: float = 0.92, open_iter: int = 1) -> np.ndarray:
    """Stained-foreground mask on a low-res thumbnail. ``open_iter`` removes specks; it also erases isolated
    objects narrower than ~3 thumbnail px, so detection tile selection uses ``open_iter=0``."""
    rgb = thumb.astype(np.float32) / 255.0
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    gray = rgb.mean(-1)
    fg = (sat > sat_min) | (gray < dark_max * 0.85)
    # exclude pure-black (pen/scanner edge) pixels
    fg &= gray > 0.08
    if open_iter:
        fg = ndi.binary_opening(fg, iterations=open_iter)
    return fg


def laplacian_var(gray: np.ndarray) -> float:
    lap = ndi.laplace(gray.astype(np.float32))
    return float(lap.var())


def tile_grid(slide: SlideBase, tile_um: float, thumb_mpp: float, min_fg: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Return tiles (level-0 px coords) whose foreground fraction >= ``min_fg`` and the thumbnail mask."""
    thumb = slide.thumbnail(thumb_mpp)
    fg = foreground_mask(thumb)
    W0, H0 = slide.dimensions
    tile0 = tile_um / slide.mpp
    scale = slide.mpp / thumb_mpp  # level0 px -> thumb px
    rows = []
    for ty, y in enumerate(np.arange(0, H0, tile0)):
        for tx, x in enumerate(np.arange(0, W0, tile0)):
            ys, xs = int(y * scale), int(x * scale)
            ye, xe = int(np.ceil((y + tile0) * scale)), int(np.ceil((x + tile0) * scale))
            patch = fg[ys:ye, xs:xe]
            frac = float(patch.mean()) if patch.size else 0.0
            if frac >= min_fg:
                rows.append({"tx": tx, "ty": ty, "x0": float(x), "y0": float(y), "fg_frac": frac})
    return pd.DataFrame(rows), fg


def focus_scores(slide: SlideBase, tiles: pd.DataFrame, tile_um: float, preview_mpp: float = 1.0,
                 workers: int | None = None) -> np.ndarray:
    # tile reads dominate (I/O + JPEG decode, both release the GIL), so threads give a near-linear speed-up
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

    def one(xy):
        return laplacian_var(slide.read_region_mpp(xy[0], xy[1], tile_um, tile_um, preview_mpp).mean(-1))

    xy = list(zip(tiles.x0, tiles.y0))
    if workers <= 1:
        return np.array([one(p) for p in xy], dtype=np.float32)
    with ThreadPoolExecutor(workers) as ex:
        return np.fromiter(ex.map(one, xy, chunksize=64), dtype=np.float32, count=len(xy))


def run_slide_qc(slide: SlideBase, cfg) -> tuple[pd.DataFrame, dict]:
    q = cfg.qc
    tiles, fg = tile_grid(slide, q.tile_um, q.thumb_mpp, q.min_foreground_frac)
    if len(tiles):
        tiles["focus"] = focus_scores(slide, tiles, q.tile_um)
        tiles["in_focus"] = tiles.focus >= q.focus_min
    summary = {
        "n_tiles_fg": int(len(tiles)),
        "fg_frac_slide": float(fg.mean()),
        "frac_in_focus": float(tiles.in_focus.mean()) if len(tiles) else 0.0,
        "focus_median": float(tiles.focus.median()) if len(tiles) else 0.0,
        "read_errors": int(getattr(slide, "read_errors", 0)),  # corrupt image tiles replaced by fallback reads
    }
    return tiles, summary
