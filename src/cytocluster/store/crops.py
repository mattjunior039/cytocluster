"""Fixed-physical-FOV cell crops stored in tar shards with a parquet index of byte offsets.

Tar shards keep file counts low on network storage (millions of loose JPEGs are slow on GPFS/SMB) and remain
readable with standard tools and WebDataset. The index stores data offsets for O(1) random access.
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely import wkt as _wkt

from cytocluster.io.slides import SlideBase


def polygon_mask(wkt: str, cx: float, cy: float, fov0: float, out_px: int) -> np.ndarray:
    """Rasterise a level-0 polygon into a crop centred at (cx, cy) spanning ``fov0`` level-0 px."""
    poly = _wkt.loads(wkt)
    s = out_px / fov0
    ox, oy = cx - fov0 / 2, cy - fov0 / 2
    pts = [((x - ox) * s, (y - oy) * s) for x, y in poly.exterior.coords]
    m = Image.new("L", (out_px, out_px), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.asarray(m)


def read_cell_crop(slide: SlideBase, cx: float, cy: float, fov_um: float, out_px: int) -> np.ndarray:
    fov0 = fov_um / slide.mpp
    return slide.read_region_mpp(cx - fov0 / 2, cy - fov0 / 2, fov_um, fov_um, fov_um / out_px)


def _encode(img: np.ndarray, fmt: str, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    if fmt == "jpg":
        Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    else:
        Image.fromarray(img).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class ShardWriter:
    def __init__(self, out_dir: str | Path, prefix: str, shard_size: int):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix, self.shard_size = prefix, shard_size
        self.k, self.n_in_shard, self.tar, self.path = -1, 0, None, None
        self.rows: list[dict] = []

    def _roll(self):
        if self.tar is not None:
            self.tar.close()
            os.replace(self.path + ".part", self.path)
        self.k += 1
        self.n_in_shard = 0
        self.path = str(self.out_dir / f"{self.prefix}-{self.k:04d}.tar")
        self.tar = tarfile.open(self.path + ".part", "w", format=tarfile.USTAR_FORMAT)

    def add(self, key: str, files: dict[str, bytes]) -> dict:
        if self.tar is None or self.n_in_shard >= self.shard_size:
            self._roll()
        rec = {"cell_id": key, "shard": os.path.basename(self.path)}
        for ext, data in files.items():
            ti = tarfile.TarInfo(f"{key}.{ext}")
            ti.size = len(data)
            self.tar.addfile(ti, io.BytesIO(data))
            # data starts right after the 512-byte header (names < 100 chars, no pax header)
            rec[f"off_{ext.replace('.', '_')}"] = self.tar.offset - _round512(len(data))
            rec[f"len_{ext.replace('.', '_')}"] = len(data)
        self.n_in_shard += 1
        self.rows.append(rec)
        return rec

    def close(self) -> pd.DataFrame:
        if self.tar is not None:
            self.tar.close()
            os.replace(self.path + ".part", self.path)
            self.tar = None
        return pd.DataFrame(self.rows)


def _round512(n: int) -> int:
    return (n + 511) // 512 * 512


def cap_small_cells(cells: pd.DataFrame, max_small: int | None, seed: str = "0") -> pd.DataFrame:
    """Keep every non-small object and at most ``max_small`` randomly chosen ``is_small`` objects (lymphocytes,
    neutrophils, debris can be >80% of an inflamed slide). The detect table keeps the full counts."""
    if not max_small or "is_small" not in cells:
        return cells
    small = cells.is_small.to_numpy(bool)
    if small.sum() <= max_small:
        return cells
    rng = np.random.default_rng(int(hashlib.sha1(seed.encode()).hexdigest()[:8], 16))
    keep = ~small
    keep[rng.choice(np.flatnonzero(small), int(max_small), replace=False)] = True
    return cells[keep].reset_index(drop=True)


def write_slide_crops(slide: SlideBase, cells: pd.DataFrame, out_dir: str | Path, cfg, prefix: str) -> pd.DataFrame:
    c = cfg.crops
    w = ShardWriter(out_dir, prefix, int(c.shard_size))
    fov0 = c.fov_um / slide.mpp
    for r in cells.itertuples():
        img = read_cell_crop(slide, r.cx, r.cy, c.fov_um, c.out_px)
        files = {"jpg": _encode(img, "jpg", c.jpeg_quality)}
        if c.save_mask and isinstance(getattr(r, "wkt", None), str):
            files["mask.png"] = _encode(polygon_mask(r.wkt, r.cx, r.cy, fov0, c.out_px), "png")
        if getattr(r, "is_group", False):
            ctx = read_cell_crop(slide, r.cx, r.cy, c.group_fov_um, c.out_px)
            files["ctx.jpg"] = _encode(ctx, "jpg", c.jpeg_quality)
        w.add(r.cell_id, files)
    idx = w.close()
    idx["shard_dir"] = str(out_dir)
    idx["fov_um"] = c.fov_um
    idx["crop_mpp"] = c.fov_um / c.out_px
    return idx


class CropReader:
    """Random access to crops via the index.

    Keeps at most ``max_open`` shard handles open (least recently used are closed): a cohort has >10k
    shards, and cross-slide reads (naming, review) would otherwise exhaust the 1024 open-file limit.
    """

    def __init__(self, index: pd.DataFrame, max_open: int = 64):
        self.index = index.set_index("cell_id", drop=False) if "cell_id" in index else index
        self.max_open = max(1, int(max_open))
        self._fh: dict[str, object] = {}

    def _read(self, shard_path: str, off: int, n: int) -> bytes:
        fh = self._fh.pop(shard_path, None)
        if fh is None:
            while len(self._fh) >= self.max_open:
                self._fh.pop(next(iter(self._fh))).close()
            fh = open(shard_path, "rb")
        self._fh[shard_path] = fh
        fh.seek(int(off))
        return fh.read(int(n))

    def get(self, row, kind: str = "jpg") -> np.ndarray | None:
        key = kind.replace(".", "_")
        off = getattr(row, f"off_{key}", None) if not isinstance(row, dict) else row.get(f"off_{key}")
        if off is None or (isinstance(off, float) and np.isnan(off)):
            return None
        n = getattr(row, f"len_{key}") if not isinstance(row, dict) else row[f"len_{key}"]
        sd = row.shard_dir if not isinstance(row, dict) else row["shard_dir"]
        sh = row.shard if not isinstance(row, dict) else row["shard"]
        data = self._read(os.path.join(sd, sh), off, n)
        return np.asarray(Image.open(io.BytesIO(data)))

    def image(self, cell_id: str, kind: str = "jpg") -> np.ndarray | None:
        return self.get(self.index.loc[cell_id], kind)

    def close(self):
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()

    def __getstate__(self):  # picklable for DataLoader workers
        return {"index": self.index, "max_open": self.max_open, "_fh": {}}
