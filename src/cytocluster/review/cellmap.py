"""2-D (and 3-D) map of the clustering for the review app's Map tab.

A UMAP of the batch-corrected embeddings (the space the clusters were found in) for every cell in the review bundle
that a reviewer may see with its cluster (exemplars, purity pools, candidates, label-next pool), plus a slide-balanced
random sample so the map also shows the cohort's real density, plus a floor of cells per L2 cluster so small clusters
are visible. Held-out cells are never placed on the map (it shows their cluster).

Writes ``map.parquet`` (one row per point: cell_id, slide_uid, l1, l2, x, y, optional x3/y3/z3 of a separate 3-D UMAP
of the same cells, src, scores, position, crop-index columns so the app can serve crops of cells outside the bundle)
and ``map.json`` into the review bundle. ``add_3d`` adds the 3-D layout to an existing map without redoing the 2-D one.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cytocluster.review.build import CROP_COLS
from cytocluster.utils.common import atomic_write_parquet

log = logging.getLogger(__name__)

SLIDE_COLS = ["cell_id", "atypia_score", "rare_score", "area_um2", "cx", "cy"]


def select_cells(cells: pd.DataFrame, bundle_ids, held_ids, n_random: int, min_per_l2: int,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Positions (sorted) into ``cells`` (cell_id, slide_uid, l2) and the source of each: 0 bundle, 1 random
    (slide-balanced), 2 small-cluster floor."""
    rng = np.random.default_rng([int(seed), 0x3A9])
    held = cells.cell_id.isin(held_ids).to_numpy()
    src = np.full(len(cells), -1, np.int8)
    src[cells.cell_id.isin(bundle_ids).to_numpy() & ~held] = 0
    groups = cells.groupby("slide_uid", sort=True, observed=True).indices
    quota = int(np.ceil(n_random / max(1, len(groups)))) if n_random > 0 else 0
    for idx in groups.values():
        free = idx[src[idx] < 0]
        free = free[~held[free]]
        if quota and len(free):
            src[rng.choice(free, min(quota, len(free)), replace=False)] = 1
    if min_per_l2 > 0:
        codes, uniq = pd.factorize(cells.l2.astype(str))
        have = np.bincount(codes[src >= 0], minlength=len(uniq))
        for c in np.flatnonzero(have < min_per_l2):
            free = np.flatnonzero((codes == c) & (src < 0) & ~held)
            k = min(min_per_l2 - int(have[c]), len(free))
            if k > 0:
                src[rng.choice(free, k, replace=False)] = 2
    pos = np.flatnonzero(src >= 0)
    return pos, src[pos]


def embed(X: np.ndarray, dim: int = 2, n_neighbors: int = 30, min_dist: float = 0.1, seed: int | None = None,
          n_jobs: int = -1) -> np.ndarray:
    """UMAP to ``dim`` dimensions, centred and scaled so the longest side spans [-1, 1]. ``seed=None`` keeps it
    parallel."""
    import umap

    if len(X) <= n_neighbors + 1:   # too few points for a neighbour graph (tests / tiny bundles)
        Y = np.zeros((len(X), dim), np.float32)
        if len(X) > 1:
            t = np.linspace(-1, 1, len(X))
            Y[:, 0] = t
            if dim > 2:
                Y[:, 2] = np.sin(np.pi * t) * 0.5
        return Y
    Y = umap.UMAP(n_components=dim, n_neighbors=n_neighbors, min_dist=min_dist, metric="euclidean", init="spectral",
                  low_memory=True, random_state=seed, n_jobs=n_jobs, verbose=True).fit_transform(X)
    Y = Y - (Y.max(0) + Y.min(0)) / 2
    return (Y / max(1e-9, float(np.abs(Y).max()))).astype(np.float32)


def embed_2d(X: np.ndarray, n_neighbors: int = 30, min_dist: float = 0.1, seed: int | None = None,
             n_jobs: int = -1) -> np.ndarray:
    return embed(X, 2, n_neighbors, min_dist, seed, n_jobs)


def _set_3d(m: pd.DataFrame, X: np.ndarray, opts: dict, n_jobs: int) -> None:
    Y3 = embed(X, 3, int(opts.get("n_neighbors", 30)), float(opts.get("min_dist", 0.1)), opts.get("seed", None), n_jobs)
    m["x3"], m["y3"], m["z3"] = Y3[:, 0], Y3[:, 1], Y3[:, 2]


def take_rows(Z: np.ndarray, pos: np.ndarray, block: int = 1 << 19) -> np.ndarray:
    """``Z[pos]`` as float32 for sorted ``pos``. Memmaps on network storage are read in sequential blocks: scattered
    page faults on dartfs run at ~1 MB/s, sequential reads at hundreds."""
    pos = np.asarray(pos, dtype=np.int64)
    if not isinstance(Z, np.memmap) or not Z.flags.c_contiguous or Z.ndim != 2 or len(pos) == 0:
        return np.asarray(Z[pos], dtype=np.float32)
    out = np.empty((len(pos), Z.shape[1]), np.float32)
    rb = Z.shape[1] * Z.dtype.itemsize
    with open(Z.filename, "rb") as f:
        for start in range(0, Z.shape[0], block):
            i0, i1 = np.searchsorted(pos, [start, min(start + block, Z.shape[0])])
            if i0 == i1:
                continue
            a, e = int(pos[i0]), int(pos[i1 - 1]) + 1
            f.seek(Z.offset + a * rb)
            arr = np.frombuffer(f.read((e - a) * rb), dtype=Z.dtype).reshape(-1, Z.shape[1])
            out[i0:i1] = arr[pos[i0:i1] - a]
    return out


def build_map(cells: pd.DataFrame, Z: np.ndarray, bundle_dir: str | Path, crops_dir: str | Path, opts: dict,
              seed: int = 0, n_jobs: int = -1) -> pd.DataFrame:
    """``cells`` (cell_id, slide_uid, l1, l2) aligned with the batch-corrected embeddings ``Z`` (may be a memmap)."""
    b, crops_dir = Path(bundle_dir), Path(crops_dir)
    t0 = time.time()
    shown = pd.read_parquet(b / "crop_index.parquet", columns=["cell_id"]).cell_id
    held = pd.read_parquet(b / "heldout.parquet", columns=["cell_id"]).cell_id if (b / "heldout.parquet").exists() else []
    pos, src = select_cells(cells, set(shown), set(held), int(opts.get("n_random", 150_000)),
                            int(opts.get("min_per_l2", 300)), seed)
    log.info("map: %d cells (%d bundle, %d random, %d small-cluster floor)", len(pos), (src == 0).sum(),
             (src == 1).sum(), (src == 2).sum())
    X = take_rows(Z, pos)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8      # cosine geometry, as in clustering
    log.info("map: embeddings loaded (%.0fs)", time.time() - t0)
    Y = embed_2d(X, int(opts.get("n_neighbors", 30)), float(opts.get("min_dist", 0.1)),
                 opts.get("seed", None), n_jobs)
    log.info("map: UMAP done (%.0fs)", time.time() - t0)
    m = cells.iloc[pos][["cell_id", "slide_uid", "l1", "l2"]].reset_index(drop=True)
    for c in ("slide_uid", "l1", "l2"):
        m[c] = m[c].astype(str)
    m["x"], m["y"] = Y[:, 0], Y[:, 1]
    if opts.get("three_d", True):
        _set_3d(m, X, opts, n_jobs)
        log.info("map: 3-D UMAP done (%.0fs)", time.time() - t0)
    m["src"] = pd.Categorical.from_codes(src, ["bundle", "random", "floor"])
    extra = []
    for uid, g in m.groupby("slide_uid", sort=True):
        want = set(g.cell_id)
        sp = b / "slides" / f"{uid}.parquet"
        parts = []
        if sp.exists():
            s = pd.read_parquet(sp)
            parts.append(s.loc[s.cell_id.isin(want), [c for c in SLIDE_COLS if c in s]].set_index("cell_id"))
        ip = crops_dir / f"{uid}.index.parquet"
        if ip.exists():
            have = set(pq.read_schema(ip).names)
            ci = pd.read_parquet(ip, columns=[c for c in CROP_COLS if c != "slide_uid" and c in have])
            parts.append(ci[ci.cell_id.isin(want)].set_index("cell_id"))
        if parts:
            extra.append(pd.concat(parts, axis=1))
    if extra:
        e = pd.concat(extra)
        e = e.loc[:, ~e.columns.duplicated()]
        m = m.merge(e, left_on="cell_id", right_index=True, how="left")
    for c in ("atypia_score", "rare_score", "area_um2", "cx", "cy"):
        if c in m:
            m[c] = m[c].astype(np.float32)
    atomic_write_parquet(m, b / "map.parquet")
    (b / "map.json").write_text(json.dumps({"n": len(m), "method": "umap", **{k: opts.get(k) for k in
                                ("n_random", "min_per_l2", "n_neighbors", "min_dist")}, "three_d": "x3" in m,
                                "sources": m.src.value_counts().to_dict(), "seconds": round(time.time() - t0)},
                                indent=1))
    log.info("map -> %s (%d points, %.0fs)", b / "map.parquet", len(m), time.time() - t0)
    return m


def add_3d(cells: pd.DataFrame, Z: np.ndarray, bundle_dir: str | Path, opts: dict, n_jobs: int = -1) -> pd.DataFrame:
    """Add a 3-D UMAP (x3, y3, z3) of the existing map's cells to ``map.parquet``; the 2-D layout is kept."""
    b, t0 = Path(bundle_dir), time.time()
    m = pd.read_parquet(b / "map.parquet")
    where = pd.Series(np.arange(len(cells)), index=cells.cell_id.astype(str).to_numpy())
    pos = where.reindex(m.cell_id.astype(str)).to_numpy()
    if np.isnan(pos).any():
        raise ValueError(f"{int(np.isnan(pos).sum())} map cells are not in the clustering; rebuild with review-map")
    pos = pos.astype(np.int64)
    order = np.argsort(pos)
    X = np.empty((len(pos), Z.shape[1]), np.float32)
    X[order] = take_rows(Z, pos[order])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    log.info("map 3-D: %d embeddings loaded (%.0fs)", len(X), time.time() - t0)
    _set_3d(m, X, opts, n_jobs)
    atomic_write_parquet(m, b / "map.parquet")
    jp = b / "map.json"
    meta = json.loads(jp.read_text()) if jp.exists() else {"n": len(m), "method": "umap"}
    meta.update(three_d=True, seconds_3d=round(time.time() - t0))
    jp.write_text(json.dumps(meta, indent=1))
    log.info("map 3-D -> %s (%.0fs)", b / "map.parquet", time.time() - t0)
    return m
