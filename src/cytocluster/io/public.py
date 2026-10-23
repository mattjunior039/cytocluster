"""Loaders for labelled single-cell image sets (RIVA, SIPaKMeD, Herlev, Honduras) in ``clean_data_pngs``.

Filename conventions (from the Pipeline_New audit):
  RIVA_<cellcls>_<imagecls>_<i>_<j>_a#_k#.png
  SIPaKMeD_<cls>_###_cyt##.png
  Herlev_<cls words>_<id>_<train|test>.png
  Honduras_<cls>_<slide>__tx#_ty#_cell###_c0.xx.png   (own slides; provenance of labels unclear)
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

_HON = re.compile(r"^Honduras_(?P<cls>[A-Za-z\-]+)_(?P<slide>\d+)__tx(?P<tx>\d+)_ty(?P<ty>\d+)_cell(?P<cell>\d+)_c(?P<conf>[\d.]+)\.png$")


def norm_label(s: str) -> str:
    s = re.sub(r"[\s\-]+", "_", s.strip().lower())
    return s.replace("superficiel", "superficial")


def parse_name(name: str) -> dict | None:
    meta = _parse_name(name)
    if meta is not None:
        meta["label_raw"] = norm_label(meta["label_raw"])
    return meta


def _parse_name(name: str) -> dict | None:
    if not name.lower().endswith(".png"):
        return None
    parts = name[:-4].split("_")
    src = parts[0]
    if src == "RIVA" and len(parts) >= 3:
        return {"source": "riva", "label_raw": parts[1].lower(), "image_label": parts[2].lower(), "group": "_".join(parts[3:5])}
    if src == "SIPaKMeD" and len(parts) >= 3:
        return {"source": "sipakmed", "label_raw": parts[1].lower(), "group": parts[2]}
    if src == "Herlev" and len(parts) >= 3:
        split = parts[-1] if parts[-1] in ("train", "test") else None
        body = parts[1:-1] if split else parts[1:]
        cls = [p for p in body if not re.match(r"^[\d\-]+$", p)]
        ids = [p for p in body if re.match(r"^[\d\-]+$", p)]
        return {"source": "herlev", "label_raw": " ".join(cls).lower(), "group": ids[0] if ids else "", "split": split}
    m = _HON.match(name)
    if m:
        d = m.groupdict()
        return {
            "source": "honduras",
            "label_raw": d["cls"].lower(),
            "slide_name": d["slide"],
            "group": d["slide"],
            "tile_x": int(d["tx"]),
            "tile_y": int(d["ty"]),
            "model_conf": float(d["conf"]),
        }
    return None


def _list_names(root: str | Path):
    try:
        with os.scandir(root) as it:
            for e in it:
                yield e.name
    except OSError:  # SMB mounts on macOS can fail scandir with EINVAL; `ls -f` streams fine
        import subprocess

        proc = subprocess.Popen(["ls", "-f", str(root)], stdout=subprocess.PIPE, text=True)
        try:
            for line in proc.stdout:
                yield line.rstrip("\n")
        finally:
            proc.kill()


def index_public(root: str | Path, limit: int | None = None) -> pd.DataFrame:
    """Index PNGs in one directory listing; never recursive (the share is slow)."""
    rows = []
    for name in _list_names(root):
        meta = parse_name(name)
        if meta is None:
            continue
        meta["path"] = os.path.join(str(root), name)
        rows.append(meta)
        if limit and len(rows) >= limit:
            break
    return pd.DataFrame(rows)
