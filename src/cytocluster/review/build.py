"""Build a self-contained review bundle (small parquet files) from clustering outputs."""

from __future__ import annotations

import json
import logging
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


def candidate_list(cells: pd.DataFrame, n_rare: int, per_slide: int) -> pd.DataFrame:
    """Cells to review individually: the top unsupervised outliers (``rare_score``) and, slide-balanced so one
    heavily abnormal slide cannot fill the list, the top ``per_slide`` atypia-probe cells of every slide.
    Interleaved by rank within each source; ``why`` says which list(s) a cell came from."""
    cols = ["cell_id", "slide_uid", "l1", "l2"] + [c for c in ("rare_score", "atypia_score") if c in cells]
    parts = []
    if "rare_score" in cells:
        parts.append(cells.nlargest(n_rare, "rare_score")[cols].assign(why="outlier"))
    if "atypia_score" in cells and per_slide:
        top = cells.sort_values("atypia_score", ascending=False, kind="stable").groupby("slide_uid").head(per_slide)
        parts.append(top[cols].assign(why="atypia"))
    if not parts:
        return pd.DataFrame()
    parts = [p.assign(_rank=np.arange(len(p))) for p in parts]
    df = pd.concat(parts, ignore_index=True)
    why = df.groupby("cell_id").why.agg(lambda s: "+".join(sorted(set(s))))
    df = df.sort_values(["_rank", "why"], kind="stable").drop_duplicates("cell_id")
    return df.assign(why=df.cell_id.map(why)).drop(columns="_rank").reset_index(drop=True)


def build_bundle(cells: pd.DataFrame, Z: np.ndarray, out_dir: str | Path, cfg, stability: pd.DataFrame | None = None,
                 names: pd.DataFrame | None = None, pool_per_cluster: int = 600, n_rare: int = 2000) -> Path:
    """``cells`` rows align with ``Z``; must contain cell_id, slide_uid, l1, l2 and crop-index columns."""
    r = cfg.review
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.run.seed)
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
            pool = np.setdiff1d(members, np.concatenate([t, b, o]))
            pool = rng.permutation(pool)[:pool_per_cluster]
            for k, i in enumerate(pool):
                pool_rows.append({"cluster": c, "level": level, "order": k, "cell_id": cells.cell_id.iat[i]})
    ex = pd.DataFrame(ex_rows)
    pool = pd.DataFrame(pool_rows)
    rare = candidate_list(cells, n_rare, int(cfg.get("atypia", {}).get("top_per_slide", 50)))
    shown = set(ex.cell_id) | set(pool.cell_id) | set(rare.cell_id if len(rare) else [])
    cols = [c for c in CROP_COLS if c in cells]
    crop_index = cells.loc[cells.cell_id.isin(shown), cols + [c for c in ("slide_uid", "l1", "l2") if c in cells]]
    atomic_write_parquet(cards, out / "clusters.parquet")
    atomic_write_parquet(ex, out / "exemplars.parquet")
    atomic_write_parquet(pool, out / "purity_pool.parquet")
    atomic_write_parquet(crop_index, out / "crop_index.parquet")
    if len(rare):
        atomic_write_parquet(rare, out / "rare.parquet")
    (out / "bundle.json").write_text(json.dumps({"n_cells": len(cells), "n_l1": int(cells.l1.nunique()),
                                                 "n_l2": int(cells.l2.nunique()), "run_tag": cfg.run.tag}, indent=1))
    log.info("review bundle: %d clusters, %d exemplars, %d pool cells -> %s", len(cards), len(ex), len(pool), out)
    return out
