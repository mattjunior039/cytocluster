"""Encoder benchmark: encoders x FOV x pooling on proxy-labelled sets.

Label sets
  geojson   in-domain pathologist labels (benign/atypical/dysplasia), crops cut at label centroids; group=slide
  sipakmed/herlev/riva   public single-cell PNGs (domain shift); group = image/patient id where available
  unlabelled in-domain cells (optional) -> slide-leakage metric
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cytocluster.embed.extract import CropDataset, embed_dataset, load_embeddings, save_embeddings
from cytocluster.encoders.registry import build_encoder
from cytocluster.eval.probe import cluster_eval, knn_eval, linear_probe, slide_leakage

log = logging.getLogger(__name__)


def sample_public(df: pd.DataFrame, per_class: int, sources: list[str], seed: int = 0) -> pd.DataFrame:
    # shuffle + head: pandas 3 ``groupby.apply`` drops the grouping columns
    df = df[df.source.isin(sources)].sample(frac=1.0, random_state=seed)
    return df.groupby(["source", "label_raw"]).head(per_class).reset_index(drop=True)


def build_label_crops(labels: pd.DataFrame, manifest: pd.DataFrame, out_dir: str, cfg) -> pd.DataFrame:
    """Crops centred on labelled annotations (no detector involved) for in-domain benchmarking."""
    from cytocluster.io.slides import open_slide
    from cytocluster.store.crops import write_slide_crops

    paths = dict(zip(manifest.slide_uid, manifest.path))
    frames = []
    for uid, g in labels.groupby("slide_uid"):
        if uid not in paths:
            continue
        cells = g.assign(cell_id=[f"{uid}_L{i:05d}" for i in range(len(g))]).reset_index(drop=True)
        s = open_slide(paths[uid])
        idx = write_slide_crops(s, cells, out_dir, cfg, prefix=f"labels-{uid}")
        s.close()
        frames.append(idx.merge(cells[["cell_id", "slide_uid", "label", "label_raw", "ann_id"]], on="cell_id"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _metrics(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None, cfg) -> dict:
    b = cfg.bench
    m = {}
    m.update(knn_eval(X, y, groups, tuple(b.knn_k), b.knn_t))
    m.update(linear_probe(X, y, groups))
    m.update(cluster_eval(X, y, tuple(b.cluster_k)))
    return m


def run_bench(cfg, sets: dict[str, pd.DataFrame], encoders: list[str], device: str, out_dir: str,
              unlabelled: pd.DataFrame | None = None) -> pd.DataFrame:
    """``sets``: name -> DataFrame with crop-store columns or ``path``, plus ``label`` and ``group``."""
    out = Path(out_dir)
    (out / "emb").mkdir(parents=True, exist_ok=True)
    rows = []
    poolings = list(cfg.encoders.pooling)
    for enc in encoders:
        try:
            model, info = build_encoder(enc, cfg)
        except Exception as e:  # gated access / missing package -> skip, keep going
            log.warning("skipping encoder %s: %s", enc, e)
            rows.append({"encoder": enc, "error": str(e)[:300]})
            continue
        for name, df in {**sets, **({"_unlabelled": unlabelled} if unlabelled is not None else {})}.items():
            fovs = [None] if "path" in df.columns else list(cfg.bench.fovs_um)
            for fov in fovs:
                tag = f"{enc}__{name}__fov{fov or 'native'}"
                cache = out / "emb" / tag
                done = Path(str(cache) + ".done")
                if done.exists():
                    embs = {p: np.load(str(cache) + f".{p}.npy") for p in poolings}
                else:
                    ds = CropDataset(df, info, fov)
                    embs = embed_dataset(model, ds, poolings, device, cfg.embed.batch_size, cfg.run.num_workers,
                                         cfg.encoders.tta, cfg.embed.fp16)
                    for p, e in embs.items():
                        np.save(str(cache) + f".{p}.npy", e.astype(np.float16))
                    done.touch()
                for p, X in embs.items():
                    X = np.asarray(X, dtype=np.float32)
                    rec = {"encoder": enc, "set": name, "fov_um": fov, "pooling": p, "dim": X.shape[1], "n": len(X)}
                    if name == "_unlabelled":
                        rec.update(slide_leakage(X, df.slide_uid.to_numpy()))
                    else:
                        groups = df["group"].astype(str).to_numpy() if "group" in df else None
                        rec.update(_metrics(X, df["label"].astype(str).to_numpy(), groups, cfg))
                    rows.append(rec)
                    log.info("%s %s: %s", tag, p, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)})
        del model
        _free_gpu()
    res = pd.DataFrame(rows)
    res.to_csv(out / "bench_results.csv", index=False)
    summary = rank_encoders(res)
    summary.to_csv(out / "bench_ranking.csv", index=False)
    (out / "bench_winner.json").write_text(json.dumps(summary.iloc[0].to_dict() if len(summary) else {}, default=str))
    return res


def rank_encoders(res: pd.DataFrame) -> pd.DataFrame:
    """Composite = mean over labelled sets of (kNN20 bAcc + linear bAcc + k16 NMI)/3; in-domain (geojson) weighted 2x,
    minus 0.05 * log(slide leakage) when available."""
    if res.empty or "knn20_bacc" not in res:
        return pd.DataFrame()
    lab = res[res.set != "_unlabelled"].dropna(subset=["knn20_bacc"]).copy()
    lab["score"] = (lab.knn20_bacc + lab.lin_bacc + lab.get("k16_nmi", 0)) / 3
    lab["w"] = np.where(lab.set == "geojson", 2.0, 1.0)
    keys = ["encoder", "fov_um", "pooling"]
    lab["fov_key"] = lab.fov_um.fillna(-1)
    # public sets have native FOV: broadcast them across in-domain FOVs
    agg = []
    for (enc, pool_), g in lab.groupby(["encoder", "pooling"]):
        fovs = sorted(set(g.fov_key) - {-1}) or [-1]
        for fv in fovs:
            gg = g[(g.fov_key == fv) | (g.fov_key == -1)]
            agg.append({"encoder": enc, "pooling": pool_, "fov_um": None if fv == -1 else fv,
                        "score": float(np.average(gg.score, weights=gg.w)), "n_sets": len(gg)})
    agg = pd.DataFrame(agg)
    unl = res[res.set == "_unlabelled"]
    if len(unl) and "slide_leakage" in unl:
        agg = agg.merge(unl[keys + ["slide_leakage"]], on=keys, how="left")
        agg["score_adj"] = agg.score - 0.05 * np.log(agg.slide_leakage.fillna(1.0).clip(lower=1.0))
    else:
        agg["score_adj"] = agg.score
    return agg.sort_values("score_adj", ascending=False).reset_index(drop=True)


def _free_gpu():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


__all__ = ["run_bench", "rank_encoders", "build_label_crops", "sample_public", "load_embeddings", "save_embeddings"]
