"""Portable review package: a self-contained copy of a review bundle that runs on any computer.

``pack_bundle`` copies the bundle tables and only the crops the app can show (exemplars, purity pools,
candidates, the active-learning pool) into new tar shards inside the package, with a relative crop index,
so the package needs neither the cluster nor the 2+ TB crop store. ``serve_package`` runs the app from a
package; ``merge_db`` folds a reviewer's ``review.sqlite`` back into the project database.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from cytocluster.config import PACKAGE_ROOT
from cytocluster.store.crops import ShardWriter

KINDS = ("jpg", "mask.png", "ctx.jpg")
TABLES = ("cluster_label", "purity_vote", "cell_label", "flag", "audit", "custom_class")
PRIVATE_COLS = ("shard_dir", "path", "slide_path", "file", "filename", "source_path")


def _read_shard(path: str, rows: pd.DataFrame) -> list[tuple[str, dict[str, bytes]]]:
    out = []
    with open(path, "rb") as fh:
        for r in rows.sort_values("off_jpg").itertuples(index=False):
            files = {}
            for k in KINDS:
                off, n = getattr(r, f"off_{k.replace('.', '_')}", None), getattr(r, f"len_{k.replace('.', '_')}", None)
                if off is None or pd.isna(off):
                    continue
                fh.seek(int(off))
                files[k] = fh.read(int(n))
            out.append((r.cell_id, files))
    return out


def _scrub_paths(obj):
    """Drop absolute filesystem paths (cluster layout) from bundle metadata."""
    if isinstance(obj, dict):
        return {k: _scrub_paths(v) for k, v in obj.items()
                if not (isinstance(v, str) and (v.startswith("/") or ":\\" in v))}
    if isinstance(obj, list):
        return [_scrub_paths(v) for v in obj]
    return obj


def pack_bundle(bundle_dir: str | Path, out_dir: str | Path, taxonomy_path: str | Path, settings: dict,
                wheel: str | Path | None = None, workers: int = 16, shard_size: int = 20000) -> dict:
    b, out = Path(bundle_dir), Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    ob = out / "bundle"
    ob.mkdir(parents=True, exist_ok=True)
    for f in sorted(b.iterdir()):
        if f.name == "crop_index.parquet" or f.is_dir():
            continue
        if f.suffix == ".json":
            (ob / f.name).write_text(json.dumps(_scrub_paths(json.loads(f.read_text())), indent=1))
        elif f.suffix == ".parquet":
            d = pd.read_parquet(f)
            d.drop(columns=[c for c in PRIVATE_COLS if c in d], errors="ignore").to_parquet(ob / f.name, index=False)
        else:
            shutil.copy2(f, ob / f.name)

    idx = pd.read_parquet(b / "crop_index.parquet")
    idx["_path"] = [os.path.join(d, s) for d, s in zip(idx.shard_dir, idx.shard)]
    writer = ShardWriter(ob / "crops", "part", shard_size)
    groups = [g for _, g in idx.groupby("_path", sort=True)]
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for res in ex.map(lambda g: _read_shard(g._path.iloc[0], g), groups):
            for cid, files in res:
                writer.add(cid, files)
    new = writer.close()
    new["shard_dir"] = "crops"
    keep = [c for c in idx.columns if not c.startswith(("off_", "len_")) and c not in ("shard", "shard_dir", "_path")]
    new = new.merge(idx[keep], on="cell_id", how="left")
    new.to_parquet(ob / "crop_index.parquet", index=False)

    shutil.copy2(taxonomy_path, out / "taxonomy.yaml")
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    if wheel:
        shutil.copy2(wheel, out / Path(wheel).name)
    shutil.copy2(Path(__file__).parent / "portable_start.py", out / "start.py")
    (out / "start-mac.command").write_text('#!/bin/bash\ncd "$(dirname "$0")" && python3 start.py\n')
    (out / "start-mac.command").chmod(0o755)
    (out / "start-windows.bat").write_text('@echo off\r\ncd /d "%~dp0"\r\nwhere py >nul 2>nul\r\n'
                                               'if %errorlevel%==0 (py -3 start.py) else (python start.py)\r\npause\r\n')
    guide = PACKAGE_ROOT / "docs" / "REVIEW_GUIDE.md"
    if guide.exists():
        shutil.copy2(guide, out / "REVIEW_GUIDE.md")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"cells": len(new), "shards": int(new.shard.nunique()), "bytes": size}


def serve_package(pack_dir: str | Path, db_path: str | Path | None = None, host: str = "127.0.0.1",
                  port: int = 8765):
    import uvicorn

    from cytocluster.review.app import create_app

    p = Path(pack_dir)
    s = json.loads((p / "settings.json").read_text())
    app = create_app(str(p / "bundle"), str(db_path or p / "review.sqlite"), str(p / "taxonomy.yaml"),
                     s.get("accept_lower", 0.80), s.get("reject_upper", 0.60), int(s.get("batch_n", 30)),
                     s.get("active") or {})
    print(f"CytoCluster review is running: open http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host=host, port=int(port), log_level="warning")


def merge_db(src: str | Path, dst: str | Path) -> dict[str, int]:
    """Append every row of a reviewer's DB that the project DB does not already contain (idempotent)."""
    from cytocluster.review.app import Store

    Store(str(dst))
    added = {}
    with sqlite3.connect(dst) as con:
        con.execute("ATTACH DATABASE ? AS src", (str(src),))
        have = {r[0] for r in con.execute("SELECT name FROM src.sqlite_master WHERE type='table'")}
        for t in TABLES:
            if t not in have:
                continue
            before = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            if t == "custom_class":
                con.execute(f"INSERT OR IGNORE INTO {t} SELECT * FROM src.{t}")
            else:
                con.execute(f"INSERT INTO {t} SELECT * FROM src.{t} EXCEPT SELECT * FROM main.{t}")
            added[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] - before
        con.commit()
        con.execute("DETACH DATABASE src")
    return added
