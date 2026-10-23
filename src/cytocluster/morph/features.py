"""Interpretable morphometrics per cell (used for report cards, rare-cell scoring and cluster naming).

Nucleus is estimated inside the cell mask from the haematoxylin (HED) channel; N/C ratio, nuclear size,
hyperchromasia and chromatin texture are the classic Bethesda criteria.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

FEATURES = [
    "cell_area_um2", "cell_perimeter_um", "cell_circularity", "cell_solidity", "cell_eccentricity",
    "nuc_area_um2", "nuc_eccentricity", "nuc_solidity", "nc_ratio", "nuc_hema_mean", "nuc_texture_std",
    "cyto_hema_mean", "cyto_eosin_mean", "cyto_r_over_b", "cell_od_mean", "nuc_count",
    # image-quality cues: blur, empty-glass false positives, thick/overlapping background
    "focus_lapvar", "edge_contrast", "bg_od",
]


def _regionprops(mask: np.ndarray):
    from skimage.measure import label, regionprops

    lab = label(mask)
    props = regionprops(lab)
    return lab, props


def _otsu(v: np.ndarray) -> float:
    from skimage.filters import threshold_otsu

    return float(threshold_otsu(v)) if v.size > 10 and v.std() > 1e-6 else float(v.mean())


def cell_features(img: np.ndarray, mask: np.ndarray | None, mpp: float) -> dict:
    from skimage.color import rgb2hed

    h, w = img.shape[:2]
    if mask is None or mask.max() == 0:
        yy, xx = np.mgrid[:h, :w]
        mask = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 <= (min(h, w) / 4) ** 2
    m = mask > 0
    lab, props = _regionprops(m)
    if not props:
        return {k: np.nan for k in FEATURES}
    # keep component closest to centre
    cen = np.array([h / 2, w / 2])
    p = min(props, key=lambda r: np.linalg.norm(np.array(r.centroid) - cen))
    m = lab == p.label
    a2 = mpp * mpp
    hed = rgb2hed(img)
    hema, eos = hed[..., 0], hed[..., 1]
    od = -np.log(np.clip(img.astype(np.float32) / 255.0, 1e-3, 1)).sum(-1)

    # nucleus: high-haematoxylin pixels in the cell, smoothed, largest blob
    hs = ndi.gaussian_filter(hema, 1.0)
    vals = hs[m]
    thr = max(_otsu(vals), np.percentile(vals, 60))
    nm = m & (hs > thr)
    nm = ndi.binary_opening(nm, iterations=1)
    nm = ndi.binary_fill_holes(nm)
    nlab, nprops = _regionprops(nm)
    nprops = [q for q in nprops if q.area * a2 >= 4.0]
    out = {
        "cell_area_um2": p.area * a2,
        "cell_perimeter_um": p.perimeter * mpp,
        "cell_circularity": 4 * np.pi * p.area / max(p.perimeter ** 2, 1e-6),
        "cell_solidity": p.solidity,
        "cell_eccentricity": p.eccentricity,
        "cell_od_mean": float(od[m].mean()),
        "nuc_count": len(nprops),
    }
    out.update(_quality(img, m, od))
    if nprops:
        q = max(nprops, key=lambda r: r.area)
        nmask = nlab == q.label
        cyto = m & ~nmask
        out.update(
            nuc_area_um2=q.area * a2,
            nuc_eccentricity=q.eccentricity,
            nuc_solidity=q.solidity,
            nc_ratio=q.area / max(p.area, 1),
            nuc_hema_mean=float(hema[nmask].mean()),
            nuc_texture_std=float(hema[nmask].std()),
        )
    else:
        cyto = m
        out.update(nuc_area_um2=np.nan, nuc_eccentricity=np.nan, nuc_solidity=np.nan, nc_ratio=np.nan,
                   nuc_hema_mean=np.nan, nuc_texture_std=np.nan)
    if cyto.any():
        rgb = img[cyto].astype(np.float32)
        out.update(
            cyto_hema_mean=float(hema[cyto].mean()),
            cyto_eosin_mean=float(eos[cyto].mean()),
            cyto_r_over_b=float(rgb[:, 0].mean() / max(rgb[:, 2].mean(), 1.0)),  # orangeophilia proxy
        )
    else:
        out.update(cyto_hema_mean=np.nan, cyto_eosin_mean=np.nan, cyto_r_over_b=np.nan)
    return out


def _quality(img: np.ndarray, m: np.ndarray, od: np.ndarray) -> dict:
    gray = img.astype(np.float32).mean(-1) / 255.0
    lap = ndi.laplace(ndi.gaussian_filter(gray, 0.7))
    dist = ndi.distance_transform_cdt(~m, metric="chessboard")
    near = dist <= 4
    ring = (dist > 4) & (dist <= 16)
    bg = float(np.median(od[ring])) if ring.any() else np.nan
    return {
        "focus_lapvar": float(lap[near].var() * 1e4),
        "edge_contrast": float(od[m].mean() - bg) if ring.any() else np.nan,
        "bg_od": bg,
    }


def features_for_index(reader, index: pd.DataFrame, crop_mpp: float) -> pd.DataFrame:
    rows = []
    for r in index.itertuples():
        img = reader.get(r, "jpg")
        mask = reader.get(r, "mask.png")
        f = cell_features(img, mask, crop_mpp)
        f["cell_id"] = r.cell_id
        rows.append(f)
    return pd.DataFrame(rows, columns=["cell_id", *FEATURES])


def _shard_features(args) -> pd.DataFrame:
    from cytocluster.store.crops import CropReader

    index, crop_mpp = args
    rd = CropReader(index)
    try:
        return features_for_index(rd, index, crop_mpp).set_axis(index.index)
    finally:
        rd.close()


def features_parallel(index: pd.DataFrame, crop_mpp: float, workers: int | None = None) -> pd.DataFrame:
    """Per-shard process pool (``SLURM_CPUS_PER_TASK`` workers by default); keeps the index row order."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    index = index.reset_index(drop=True)
    parts = [g for _, g in index.groupby("shard", sort=False)] if "shard" in index else [index]
    if workers <= 1 or len(parts) <= 1:
        out = [_shard_features((g, crop_mpp)) for g in parts]
    else:
        with ProcessPoolExecutor(min(workers, len(parts))) as ex:
            out = list(ex.map(_shard_features, [(g, crop_mpp) for g in parts]))
    return pd.concat(out).sort_index().reset_index(drop=True)
