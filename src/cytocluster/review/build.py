"""Build a self-contained review bundle (small parquet files) from clustering outputs."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cytocluster.cluster.report import report_cards, signature_text
from cytocluster.cluster.tree import cluster_centroids, merge_tree, nearest_neighbours, save_tree
from cytocluster.review.select import boundary_exemplars, outlier_exemplars, typical_exemplars
from cytocluster.utils.common import atomic_write_parquet

log = logging.getLogger(__name__)

CROP_COLS = ["cell_id", "shard", "shard_dir", "off_jpg", "len_jpg", "off_mask_png", "len_mask_png", "off_ctx_jpg",
             "len_ctx_jpg", "crop_mpp"]


def crop_lum_p95(rows: pd.DataFrame, workers: int = 8) -> np.ndarray:
    """95th-percentile grey level (0-255) of each row's crop; NaN where no crop. Values < ~100 are crops with no
    bright glass anywhere: scanner vignetting / dark tiles / off-coverslip, not interpretable cells."""
    from concurrent.futures import ThreadPoolExecutor

    from cytocluster.store.crops import CropReader

    rows = rows.reset_index(drop=True)
    out = np.full(len(rows), np.nan)
    if not len(rows) or not {"shard", "shard_dir", "off_jpg", "len_jpg"} <= set(rows):
        return out
    order = rows.sort_values(["shard_dir", "shard", "off_jpg"], kind="stable").index.to_numpy()

    def run(pos: np.ndarray) -> None:
        sub = rows.iloc[pos]
        rd = CropReader(sub, max_open=8)
        try:
            for k, r in zip(pos, sub.itertuples()):
                im = rd.get(r, "jpg")
                if im is not None:
                    out[k] = np.percentile(im.mean(2) if im.ndim == 3 else im, 95)
        finally:
            rd.close()

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(run, [c for c in np.array_split(order, max(1, workers)) if len(c)]))
    return out


def spatial_dedupe(df: pd.DataFrame, radius_um: float) -> pd.DataFrame:
    """Greedy in row (rank) order: drop a cell lying within ``radius_um`` of an already kept cell of the same slide
    (its crop shows the same cells). Needs cx, cy (level-0 px) and mpp; rows lacking them are kept."""
    if not radius_um or radius_um <= 0 or not len(df) or not {"cx", "cy", "mpp"} <= set(df):
        return df
    from scipy.spatial import cKDTree

    xy = df[["cx", "cy"]].to_numpy(float) * df["mpp"].to_numpy(float)[:, None]
    ok = np.isfinite(xy).all(1)
    keep = np.ones(len(df), bool)
    for idx in df.groupby("slide_uid", sort=False).indices.values():
        idx = idx[ok[idx]]  # ascending positions = rank order
        if len(idx) < 2:
            continue
        nbrs = cKDTree(xy[idx]).query_ball_point(xy[idx], radius_um)
        kept = np.zeros(len(idx), bool)
        for j in range(len(idx)):
            kept[j] = not any(kept[k] for k in nbrs[j] if k < j)
        keep[idx] = kept
    return df[keep]


def diverse_order(Zp: np.ndarray, n_groups: int, seed: int = 0) -> np.ndarray:
    """Order for a rank-ordered pool: k-means it into ``n_groups`` look-alike groups and take groups round-robin
    (best of every group by rank, then second best, ...), so one recurring look (bubbles, a coverslip edge, a
    single odd slide) fills a few slots instead of hundreds. Returns positions into ``Zp``."""
    if n_groups <= 1 or len(Zp) <= n_groups:
        return np.arange(len(Zp))
    from sklearn.cluster import KMeans

    lab = KMeans(n_groups, n_init=1, random_state=seed).fit_predict(np.asarray(Zp, np.float32))
    within = pd.Series(lab).groupby(lab).cumcount().to_numpy()
    return np.lexsort((np.arange(len(lab)), within))


def candidate_list(cells: pd.DataFrame, n_rare: int, per_slide: int, Z: np.ndarray | None = None,
                   oversample: int = 1, dedupe_um: float = 0.0, min_lum_p95: float | None = None,
                   diversity_groups: int = 0, seed: int = 0, io_workers: int = 8) -> pd.DataFrame:
    """Cells to review individually: unsupervised outliers (``rare_score``) and, slide-balanced so one heavily
    abnormal slide cannot fill the list, the top ``per_slide`` atypia-probe cells of every slide. Interleaved by
    rank within each source; ``why`` says which list(s) a cell came from.

    Clean-up (all optional): each source takes ``oversample`` x its quota, then outliers whose crop is dark
    (``min_lum_p95``) are dropped, both sources drop cells within ``dedupe_um`` of a better-ranked candidate on
    the same slide, and outliers are re-ordered for diversity over ``diversity_groups`` k-means groups of ``Z``
    (rows of ``Z`` align with ``cells``) before cutting back to the quota."""
    cols = ["cell_id", "slide_uid", "l1", "l2"] + [c for c in ("rare_score", "atypia_score") if c in cells]
    over = max(1, int(oversample))
    parts = []
    if "rare_score" in cells and n_rare:
        pool = cells.nlargest(n_rare * over, "rare_score")
        if min_lum_p95:
            pool = pool.assign(lum_p95=crop_lum_p95(pool, io_workers))
            pool = pool[~(pool.lum_p95 < min_lum_p95)]
        pool = spatial_dedupe(pool, dedupe_um)
        if Z is not None and diversity_groups and len(pool) > n_rare:
            pos = cells.index.get_indexer(pool.index)
            pool = pool.iloc[diverse_order(Z[pos], int(diversity_groups), seed)]
        keep = cols + (["lum_p95"] if "lum_p95" in pool else [])
        parts.append(pool.head(n_rare)[keep].assign(why="outlier"))
    if "atypia_score" in cells and per_slide:
        top = cells.sort_values("atypia_score", ascending=False, kind="stable").groupby("slide_uid").head(per_slide * over)
        top = spatial_dedupe(top, dedupe_um).groupby("slide_uid").head(per_slide)
        parts.append(top[cols].assign(why="atypia"))
    if not parts:
        return pd.DataFrame()
    parts = [p.assign(_rank=np.arange(len(p))) for p in parts]
    df = pd.concat(parts, ignore_index=True)
    why = df.groupby("cell_id").why.agg(lambda s: "+".join(sorted(set(s))))
    df = df.sort_values(["_rank", "why"], kind="stable").drop_duplicates("cell_id")
    return df.assign(why=df.cell_id.map(why)).drop(columns="_rank").reset_index(drop=True)


AL_SHOW = ["cell_area_um2", "nuc_area_um2", "nc_ratio", "nuc_hema_mean", "cyto_r_over_b", "nuc_count"]


def heldout_sample(n_cells: int, n: int, seed: int = 0) -> np.ndarray:
    """Sorted row positions of ``n`` uniformly random cells for blind held-out labelling (own RNG stream, so it does
    not move when other review settings change)."""
    if n <= 0 or not n_cells:
        return np.zeros(0, np.int64)
    rng = np.random.default_rng([int(seed), 0x4E1D])
    return np.sort(rng.choice(n_cells, min(int(n), n_cells), replace=False))


def write_al_pool(cells: pd.DataFrame, Z: np.ndarray, out: Path, act, must_ids, seed: int = 0,
                  exclude: np.ndarray | None = None) -> pd.DataFrame:
    """Active-learning pool for the review app: ``al_pool.parquet`` (cell ids, clusters, typicality, a few
    morphometrics for captions) + ``al_X.npy`` (float16 [embedding | weighted morphometrics], row-aligned).
    ``exclude``: row positions never put in the pool (held-out cells)."""
    from cytocluster.morph.features import FEATURES
    from cytocluster.review.active import pool_features, sample_pool, typicality

    must = np.flatnonzero(cells.cell_id.isin(set(must_ids)).to_numpy())
    groups = cells.l2.astype(str).to_numpy() if "l2" in cells else np.zeros(len(cells), int)
    pos = sample_pool(groups, int(act.get("pool_size", 200_000)), must, seed)
    if exclude is not None and len(exclude):
        pos = pos[~np.isin(pos, exclude)]
    feats = [c for c in FEATURES if c in cells]
    morph = cells[feats].iloc[pos].to_numpy(np.float64) if feats else None
    X = pool_features(np.asarray(Z[pos], np.float32), morph, float(act.get("morph_weight", 0.5)))
    typ = typicality(X, int(act.get("density_k", 20)))
    meta = cells.iloc[pos][[c for c in ["cell_id", "slide_uid", "l1", "l2"] + AL_SHOW if c in cells]].reset_index(drop=True)
    meta["typ"] = typ
    atomic_write_parquet(meta, out / "al_pool.parquet")
    tmp = out / "al_X.tmp.npy"
    np.save(tmp, X.astype(np.float16))
    os.replace(tmp, out / "al_X.npy")
    (out / "al_pool.json").write_text(json.dumps({"n": len(pos), "zdim": int(Z.shape[1]), "morph": feats,
                                                   "morph_weight": float(act.get("morph_weight", 0.5))}, indent=1))
    log.info("active-learning pool: %d cells (%d required), %d dims", len(pos), len(must), X.shape[1])
    return meta


def build_bundle(cells: pd.DataFrame, Z: np.ndarray, out_dir: str | Path, cfg, stability: pd.DataFrame | None = None,
                 names: pd.DataFrame | None = None, pool_per_cluster: int = 600, n_rare: int | None = None) -> Path:
    """``cells`` rows align with ``Z``; must contain cell_id, slide_uid, l1, l2 and crop-index columns."""
    r = cfg.review
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.run.seed)
    # blind held-out set first, so it can be kept out of every pool a reviewer labels for training
    held_pos = heldout_sample(len(cells), int(r.get("heldout_n", 0) or 0), int(cfg.run.seed))
    held = cells.iloc[held_pos][["cell_id", "slide_uid"]].reset_index(drop=True)
    held.insert(0, "order", np.random.default_rng([int(cfg.run.seed), 0x0D3D]).permutation(len(held)))
    held = held.sort_values("order").reset_index(drop=True)
    held_ids = set(held.cell_id)
    cards = pd.concat([report_cards(cells, "l1", stability), report_cards(cells, "l2", stability)], ignore_index=True)
    cards["signature"] = cards.apply(signature_text, axis=1)
    cards["parent"] = np.where(cards.level == "l2", cards.cluster.str.split(".").str[0], None)
    if names is not None and len(names):
        cards = cards.merge(names, on="cluster", how="left")
    ex_rows, pool_rows = [], []
    for level in ("l1", "l2"):
        labels = cells[level].to_numpy()
        ids, C = cluster_centroids(Z, labels)
        nb = nearest_neighbours(ids, C, 3)
        nb["level"] = level
        atomic_write_parquet(nb, out / f"neighbours_{level}.parquet")
        save_tree(merge_tree(ids, C), out / f"tree_{level}.json")
        for c in ids:
            members = np.flatnonzero(labels == c)
            t = members[typical_exemplars(Z[members], r.exemplars_typical, cfg.run.seed)]
            b = boundary_exemplars(Z, labels, c, r.exemplars_boundary, cfg.run.seed, cents=(ids, C))
            o = outlier_exemplars(Z, members, max(2, r.exemplars_boundary // 2))
            for kind, arr in (("typical", t), ("boundary", b), ("outlier", o)):
                for k, i in enumerate(arr):
                    ex_rows.append({"cluster": c, "level": level, "kind": kind, "rank": k, "cell_id": cells.cell_id.iat[i]})
            # uniform random pool for purity batches (excludes exemplars so the estimate is unbiased)
            pool = np.setdiff1d(members, np.concatenate([t, b, o, held_pos]))
            pool = rng.permutation(pool)[:pool_per_cluster]
            for k, i in enumerate(pool):
                pool_rows.append({"cluster": c, "level": level, "order": k, "cell_id": cells.cell_id.iat[i]})
    ex = pd.DataFrame(ex_rows)
    pool = pd.DataFrame(pool_rows)
    cc = r.get("candidates", None) or {}
    rare = candidate_list(cells, int(n_rare if n_rare is not None else r.get("n_rare", 2000)),
                          int(cfg.get("atypia", {}).get("top_per_slide", 50)), Z=Z,
                          oversample=int(cc.get("oversample", 1)), dedupe_um=float(cc.get("dedupe_um", 0) or 0),
                          min_lum_p95=cc.get("min_lum_p95", None), diversity_groups=int(cc.get("diversity_groups", 0) or 0),
                          seed=int(cfg.run.seed), io_workers=int(cc.get("io_workers", 8)))
    if len(rare):
        rare = rare[~rare.cell_id.isin(held_ids)].reset_index(drop=True)
        log.info("review candidates: %s", rare.why.value_counts().to_dict())
    shown = set(ex.cell_id) | set(pool.cell_id) | set(rare.cell_id if len(rare) else [])
    act = cfg.get("active", None) or {}
    if int(act.get("pool_size", 0) or 0) > 0:
        shown |= set(write_al_pool(cells, Z, out, act, shown - held_ids, int(cfg.run.seed), held_pos).cell_id)
    shown |= held_ids
    cols = [c for c in CROP_COLS if c in cells]
    crop_index = cells.loc[cells.cell_id.isin(shown), cols + [c for c in ("slide_uid", "l1", "l2") if c in cells]]
    atomic_write_parquet(cards, out / "clusters.parquet")
    atomic_write_parquet(ex, out / "exemplars.parquet")
    atomic_write_parquet(pool, out / "purity_pool.parquet")
    atomic_write_parquet(crop_index, out / "crop_index.parquet")
    if len(rare):
        atomic_write_parquet(rare, out / "rare.parquet")
    if len(held):
        atomic_write_parquet(held, out / "heldout.parquet")
        log.info("held-out set: %d uniformly random cells (blind; never used for training)", len(held))
    else:
        (out / "heldout.parquet").unlink(missing_ok=True)
    (out / "bundle.json").write_text(json.dumps({"n_cells": len(cells), "n_l1": int(cells.l1.nunique()),
                                                 "n_l2": int(cells.l2.nunique()), "run_tag": cfg.run.tag}, indent=1))
    log.info("review bundle: %d clusters, %d exemplars, %d pool cells -> %s", len(cards), len(ex), len(pool), out)
    return out
