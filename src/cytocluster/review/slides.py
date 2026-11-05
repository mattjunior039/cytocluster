"""Slide-by-slide review: per-slide tables + thumbnails (built on the cluster) and the serving-side reader.

``build_slides`` writes into the review bundle:

* ``slides.parquet``      one row per slide: size, dimensions, high-atypia / high-rare counts, thumbnail scale
* ``slide_comp.parquet``  slide x L2 composition with enrichment over the cohort share
* ``slides/<uid>.parquet`` every cell of the slide: cluster, level-0 position, area, rare and atypia scores
* ``slides/<uid>.jpg``    slide thumbnail (``thumb_px`` on the long side)

``SlideReader`` serves these to the app and, because review runs on the cluster, reads any cell's crop from the
full crop store, renders whole-slide context around a cell straight from the WSI, serves the WSI as Deep Zoom tiles
for the pan/zoom viewer and returns the detection polygons of the cells in view.
"""

from __future__ import annotations

import io
import json
import logging
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cytocluster.io import slides as slide_io
from cytocluster.utils.common import atomic_write_parquet

log = logging.getLogger(__name__)

CELL_COLS = ["cell_id", "l1", "l2", "rare_score", "atypia_score"]
POS_COLS = ["cell_id", "cx", "cy", "area_um2"]
HIGH_Q = 0.999   # "high atypia" / "high rare" = above the cohort 99.9th percentile


def _thumb(path: str, thumb_px: int) -> tuple[bytes, dict]:
    """JPEG thumbnail + geometry (level-0 size, mpp, scale = level-0 px per thumbnail px)."""
    with slide_io.open_slide(path) as s:
        w, h = s.dimensions
        scale = max(w, h) / thumb_px
        img = s.thumbnail(s.mpp * scale)
        geo = {"width": int(w), "height": int(h), "mpp": float(s.mpp), "thumb_scale": float(scale)}
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=85)
    return buf.getvalue(), geo


def build_slides(cells: pd.DataFrame, manifest: pd.DataFrame, crops_dir: str | Path, out_dir: str | Path,
                 thumb_px: int = 1600, workers: int = 8) -> pd.DataFrame:
    """``cells`` needs cell_id, slide_uid, l1, l2 (+ rare_score, atypia_score when available)."""
    out, crops_dir = Path(out_dir), Path(crops_dir)
    (out / "slides").mkdir(parents=True, exist_ok=True)
    cols = [c for c in CELL_COLS if c in cells]
    thr = {k: float(cells[k].quantile(HIGH_Q)) for k in ("atypia_score", "rare_score") if k in cells}
    cohort = cells.l2.astype(str).value_counts(normalize=True)
    groups = cells.groupby("slide_uid", sort=True, observed=True).indices
    man = manifest.set_index("slide_uid")

    def one(uid: str) -> tuple[dict, pd.DataFrame]:
        d = cells.iloc[groups[uid]][cols].reset_index(drop=True)
        ip = crops_dir / f"{uid}.index.parquet"
        if ip.exists():
            pos = pd.read_parquet(ip, columns=POS_COLS)
            d = d.merge(pos, on="cell_id", how="left")
        for c in ("cx", "cy", "area_um2", "rare_score", "atypia_score"):
            if c in d:
                d[c] = d[c].astype(np.float32)
        for c in ("l1", "l2"):
            d[c] = d[c].astype(str).astype("category")
        atomic_write_parquet(d, out / "slides" / f"{uid}.parquet")
        row = {"slide_uid": uid, "n_cells": len(d), "n_l2": int(d.l2.nunique())}
        try:
            jpg, geo = _thumb(str(man.loc[uid, "path"]), thumb_px)
            (out / "slides" / f"{uid}.jpg").write_bytes(jpg)
            row.update(geo)
        except Exception as e:  # noqa: BLE001 - a broken slide file must not stop the build
            log.warning("thumbnail failed for %s: %s", uid, e)
            m = man.loc[uid]
            dim = {k: (int(m[k]) if k in m and pd.notna(m[k]) else int(np.nanmax(d[c])) + 1)
                   for k, c in (("width", "cx"), ("height", "cy"))}
            row.update(dim, mpp=float(m["mpp"]) if "mpp" in m else np.nan, thumb_scale=np.nan)
        for k, t in thr.items():
            row[f"n_high_{k.split('_')[0]}"] = int((d[k] >= t).sum())
            row[f"max_{k.split('_')[0]}"] = float(d[k].max())
        comp = d.l2.astype(str).value_counts().rename_axis("l2").reset_index(name="n")
        comp["slide_uid"] = uid
        return row, comp

    uids = [u for u in groups if u in man.index]
    with ThreadPoolExecutor(max(1, workers)) as ex:
        res = list(ex.map(one, uids))
    slides = pd.DataFrame([r for r, _ in res])
    comp = pd.concat([c for _, c in res], ignore_index=True)
    comp["l1"] = comp.l2.str.split(".").str[0]
    comp["frac"] = comp.n / comp.groupby("slide_uid").n.transform("sum")
    comp["enrichment"] = comp.frac / comp.l2.map(cohort).astype(float)
    atomic_write_parquet(slides, out / "slides.parquet")
    atomic_write_parquet(comp, out / "slide_comp.parquet")
    (out / "slides.json").write_text(json.dumps({"high_quantile": HIGH_Q, "thresholds": thr, "thumb_px": thumb_px},
                                                indent=1))
    log.info("slide review tables: %d slides -> %s", len(slides), out)
    return slides


META_COLS = ["slide_name", "scanner_id", "scan_profile", "scan_batch", "scan_date"]   # manifest columns shown


class SlideReader:
    """Lazy per-slide access for the review app (small LRU caches; thread-safe)."""

    def __init__(self, bundle_dir: str | Path, crops_dir: str | Path | None, manifest_path: str | Path | None,
                 cache: int = 6, detect_dir: str | Path | None = None, tile_cache: int = 3000):
        b = Path(bundle_dir)
        self.dir = b / "slides"
        self.slides = pd.read_parquet(b / "slides.parquet").set_index("slide_uid", drop=False)
        self.comp = pd.read_parquet(b / "slide_comp.parquet")
        self.meta = json.loads((b / "slides.json").read_text()) if (b / "slides.json").exists() else {}
        self.crops_dir = Path(crops_dir) if crops_dir else None
        self.detect_dir = Path(detect_dir) if detect_dir else None
        man = pd.read_parquet(manifest_path) if manifest_path and Path(manifest_path).exists() else pd.DataFrame()
        self.paths = dict(zip(man.slide_uid, man.path)) if len(man) else {}
        keep = [c for c in META_COLS if c in man]
        self.manifest = man.set_index("slide_uid")[keep] if len(man) and keep else pd.DataFrame()
        self.cache = cache
        self._cells: OrderedDict = OrderedDict()
        self._crops: OrderedDict = OrderedDict()
        self._wsi: OrderedDict = OrderedDict()
        self._det: OrderedDict = OrderedDict()
        self._tiles: OrderedDict = OrderedDict()
        self.tile_cache = tile_cache
        self._lock = threading.RLock()

    def uid_of(self, cell_id: str) -> str | None:
        uid = str(cell_id).rsplit("_", 1)[0]
        return uid if uid in self.slides.index else None   # also guards the file paths built from it

    def _lru(self, store: OrderedDict, key, load):
        with self._lock:
            if key in store:
                store.move_to_end(key)
                return store[key]
            v = load()
            store[key] = v
            while len(store) > self.cache:
                old = store.popitem(last=False)[1]
                if hasattr(old, "close"):
                    old.close()
            return v

    def cells(self, uid: str) -> pd.DataFrame:
        return self._lru(self._cells, uid, lambda: pd.read_parquet(self.dir / f"{uid}.parquet").set_index(
            "cell_id", drop=False))

    def crop_index(self, uid: str) -> pd.DataFrame | None:
        if self.crops_dir is None or not (self.crops_dir / f"{uid}.index.parquet").exists():
            return None
        return self._lru(self._crops, uid, lambda: pd.read_parquet(self.crops_dir / f"{uid}.index.parquet").set_index(
            "cell_id", drop=False))

    def crop_row(self, cell_id: str):
        uid = self.uid_of(cell_id)
        idx = self.crop_index(uid) if uid else None
        return idx.loc[cell_id] if idx is not None and cell_id in idx.index else None

    def cell(self, cell_id: str) -> dict | None:
        uid = self.uid_of(cell_id)
        if uid is None:
            return None
        d = self.cells(uid)
        if cell_id not in d.index:
            return None
        r = d.loc[cell_id].to_dict()
        s = self.slides.loc[uid]
        r.update(slide_uid=uid, x=float(r.get("cx", np.nan)) / s.width, y=float(r.get("cy", np.nan)) / s.height,
                 slide_w=int(s.width), slide_h=int(s.height), mpp=float(s.mpp),
                 max_level=self.max_level(int(s.width), int(s.height)), tiles=uid in self.paths)
        return {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}

    def outline(self, uid: str, cell_id: str, grow: float = 0.0):
        """Detected outline of one cell as a shapely Polygon in level-0 px (grown by ``grow`` px), or None."""
        import shapely

        d = self.detections(uid)
        if d is None:
            return None
        w = d.loc[d.cell_id == cell_id, "wkt"]
        if not len(w) or w.iloc[0] is None:
            return None
        g = shapely.from_wkt(w.iloc[0])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        if grow:
            g = g.buffer(grow, join_style="round")
        return None if g.is_empty or g.geom_type != "Polygon" else g

    def context(self, cell_id: str, fov_um: float = 150, px: int = 512) -> bytes | None:
        """JPEG of the WSI around a cell (``fov_um`` wide), the cell outlined by its detected polygon (a ring
        around the centre when there is no outline)."""
        c = self.cell(cell_id)
        if c is None or c.get("cx") is None or c["slide_uid"] not in self.paths:
            return None
        uid = c["slide_uid"]
        with self._lock:
            wsi = self._slide(uid)
            fov0 = fov_um / wsi.mpp
            x0, y0 = c["cx"] - fov0 / 2, c["cy"] - fov0 / 2
            img = wsi.read_region_mpp(x0, y0, fov_um, fov_um, fov_um / px)
        im = Image.fromarray(img).convert("RGB")
        dr = ImageDraw.Draw(im)
        lw = max(2, px // 200)
        try:
            g = self.outline(uid, cell_id, grow=1.0 / wsi.mpp)       # 1 um outside the edge, so it stays visible
        except Exception:  # noqa: BLE001 - unreadable detection table: fall back to the ring
            g = None
        if g is not None:
            pts = [((x - x0) * px / fov0, (y - y0) * px / fov0) for x, y in g.exterior.coords]
            dr.line(pts, fill=(0, 0, 0), width=lw + 2, joint="curve")
            dr.line(pts, fill=(0, 220, 255), width=lw, joint="curve")
        else:
            r = max(6.0, 1.3 * float(np.sqrt((c.get("area_um2") or 200) / np.pi))) * px / fov_um
            m = px / 2
            dr.ellipse([m - r, m - r, m + r, m + r], outline=(0, 200, 255), width=lw)
        bar = 20 if fov_um < 300 else 100                                  # scale bar
        L = bar * px / fov_um
        dr.rectangle([px - 12 - L, px - 16, px - 12, px - 11], fill=(0, 0, 0))
        dr.text((px - 12 - L, px - 30), f"{bar} um", fill=(0, 0, 0))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def _slide(self, uid: str):
        return self._lru(self._wsi, uid, lambda: slide_io.open_slide(self.paths[uid]))

    @staticmethod
    def max_level(width: int, height: int) -> int:
        """Deep Zoom pyramid: level ``max_level`` is level-0 resolution, each level below halves it."""
        return int(math.ceil(math.log2(max(width, height, 1))))

    def tile(self, uid: str, level: int, col: int, row: int, size: int = 512, quality: int = 85) -> bytes | None:
        """One ``size`` px Deep Zoom tile of the WSI (None outside the slide). Cached; reads run in parallel
        (OpenSlide handles are thread-safe)."""
        if uid not in self.paths or uid not in self.slides.index:
            return None
        key = (uid, level, col, row, size)
        with self._lock:
            if key in self._tiles:
                self._tiles.move_to_end(key)
                return self._tiles[key]
        s = self.slides.loc[uid]
        W, H = int(s.width), int(s.height)
        top = self.max_level(W, H)
        if not 0 <= level <= top or col < 0 or row < 0:
            return None
        f = 2.0 ** (top - level)                          # level-0 px per tile px
        x0, y0 = col * size * f, row * size * f
        if x0 >= W or y0 >= H:
            return None
        w0, h0 = min(size * f, W - x0), min(size * f, H - y0)
        ow, oh = max(1, int(math.ceil(w0 / f))), max(1, int(math.ceil(h0 / f)))
        with self._lock:
            wsi = self._slide(uid)
        lv = wsi.best_level(f)
        ds = wsi.level_downsamples[lv]
        img = wsi.read_level0(int(x0), int(y0), max(1, int(round(w0 / ds))), max(1, int(round(h0 / ds))), lv)
        im = Image.fromarray(img).convert("RGB")
        if im.size != (ow, oh):
            im = im.resize((ow, oh), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
        with self._lock:
            self._tiles[key] = data
            while len(self._tiles) > self.tile_cache:
                self._tiles.popitem(last=False)
        return data

    def detections(self, uid: str) -> pd.DataFrame | None:
        """Detection table of a slide (boxes + level-0 polygon WKT), cached for a few slides."""
        if self.detect_dir is None or not (self.detect_dir / f"{uid}.parquet").exists():
            return None
        return self._lru(self._det, uid, lambda: pd.read_parquet(
            self.detect_dir / f"{uid}.parquet", columns=["cell_id", "x0", "y0", "x1", "y1", "wkt"]))

    def polygons(self, uid: str, x0: float, y0: float, x1: float, y1: float, tol: float = 1.0, limit: int = 4000,
                 cell_id: str | None = None, blind: bool = False) -> list[dict] | None:
        """Detected cells whose box meets the level-0 rectangle (or just ``cell_id``): id, L1/L2 (unless ``blind``)
        and the polygon simplified to ``tol`` level-0 px, as a flat [x, y, x, y, ...] list. Closest to the
        rectangle's centre first when there are more than ``limit``."""
        import shapely

        d = self.detections(uid)
        if d is None:
            return None
        if cell_id is not None:
            d = d[d.cell_id == cell_id]
        else:
            d = d[(d.x1 >= x0) & (d.x0 <= x1) & (d.y1 >= y0) & (d.y0 <= y1)]
            if len(d) > limit:
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                r = ((d.x0 + d.x1) / 2 - cx) ** 2 + ((d.y0 + d.y1) / 2 - cy) ** 2
                d = d.loc[r.nsmallest(limit).index]
        d = d[d.wkt.notna()]
        if not len(d):
            return []
        g = shapely.simplify(shapely.from_wkt(d.wkt.to_numpy()), max(0.0, float(tol)))
        g = np.array([x.geoms[int(np.argmax([p.area for p in x.geoms]))] if x.geom_type == "MultiPolygon" else x for x in g])
        xy, gi = shapely.get_coordinates(shapely.get_exterior_ring(g), return_index=True)
        uniq, starts = np.unique(gi, return_index=True)    # empty geometries contribute no coordinates
        rings = dict(zip(uniq.tolist(), np.split(np.round(xy).astype(np.int64), starts[1:])))
        cl = None if blind else self.cells(uid)
        out = []
        for i, cid in enumerate(d.cell_id):
            if i not in rings:
                continue
            r = {"id": cid, "p": rings[i].ravel().tolist()}
            if cl is not None and cid in cl.index:
                r["l1"], r["l2"] = str(cl.at[cid, "l1"]), str(cl.at[cid, "l2"])
            out.append(r)
        return out

    def thumb(self, uid: str) -> Path | None:
        p = self.dir / f"{uid}.jpg"
        return p if uid in self.slides.index and p.exists() else None

    def points(self, uid: str, mask: pd.Series | np.ndarray, n: int = 3000, seed: int = 0) -> list[list[float]]:
        d = self.cells(uid)[np.asarray(mask)]
        if len(d) > n:
            d = d.sample(n, random_state=seed)
        s = self.slides.loc[uid]
        return np.round(np.c_[d.cx / s.width, d.cy / s.height], 4).tolist()
