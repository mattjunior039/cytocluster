"""Validate the fitted atypia probe on the held-out Honduras crops (curated NILM / LSIL / HSIL, I-Chuang Liao).

    python scripts/validate_atypia_honduras.py -o run.tag=full -o embed.encoder=uni2h -o embed.fov_um=48 \
        -o embed.name=uni2h_fov48

Writes ``<outputs>/atypia/honduras_check/{fov48,whole}.parquet`` and prints pooled and within-slide AUROC.
Crops are 512 px PNGs of unrecorded scale; 0.25 µm/px (40x) is assumed for the FOV crop.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cytocluster.config import load_config, outputs_dir
from cytocluster.embed.extract import CropDataset, embed_dataset
from cytocluster.encoders.registry import build_encoder
from cytocluster.io.public import index_public
from cytocluster.utils.common import get_device, l2norm

CONTRASTS = {"SIL vs NILM": ["lsil", "hsil"], "HSIL vs NILM": ["hsil"], "LSIL vs NILM": ["lsil"]}


def _auc(y, s) -> float:
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def report(r: pd.DataFrame, col: str) -> None:
    for name, pos in CONTRASTS.items():
        sub = r[r.label_raw.isin([*pos, "nilm"])]
        y = sub.label_raw.isin(pos)
        w = [a for _, g in sub.groupby("slide_name") if (a := _auc(g.label_raw.isin(pos), g[col])) == a]
        print(f"  {col:13s} {name:13s} pooled {_auc(y, sub[col]):.3f}  within-slide "
              f"{np.mean(w) if w else np.nan:.3f} ({len(w)} slides)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("-o", "--override", action="append", default=[])
    ap.add_argument("--mpp", type=float, default=0.25)
    a = ap.parse_args()
    cfg = load_config(a.config, a.override)
    d = outputs_dir(cfg, "atypia")
    out = outputs_dir(cfg, "atypia", "honduras_check")
    df = index_public(cfg.paths.public_pngs)
    df = df[df.source == "honduras"].reset_index(drop=True)
    print(df.label_raw.value_counts().to_dict())
    model, info = build_encoder(cfg.embed.encoder, cfg, cfg.embed.checkpoint)
    probe = joblib.load(d / "probe.joblib")
    pooling = cfg.embed.pooling
    for tag, fov in (("fov48", cfg.embed.fov_um), ("whole", None)):
        X = embed_dataset(model, CropDataset(df, info, fov, path_mpp=a.mpp), [pooling], get_device(cfg.run.device),
                          cfg.embed.batch_size, cfg.run.num_workers, "none", cfg.embed.fp16)[pooling]
        r = pd.concat([df[["slide_name", "label_raw"]], probe.score(l2norm(np.asarray(X, np.float32)))], axis=1)
        r.to_parquet(out / f"{tag}.parquet")
        print(f"== {tag}")
        print(r.groupby("label_raw")[["atypia_raw", "atypia_score", "p_cell"]].median().round(3).to_string())
        print("  p_cell < 0.5:", r.groupby("label_raw").p_cell.apply(lambda s: round((s < 0.5).mean(), 2)).to_dict())
        for col in ("atypia_raw", "atypia_score"):
            report(r, col)


if __name__ == "__main__":
    main()
