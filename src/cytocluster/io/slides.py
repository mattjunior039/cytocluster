"""Whole-slide image access with physical-resolution (µm/px) aware region reads.

Only the pyramid image data is ever read: label/macro associated images are never accessed or exported.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import os
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

log = logging.getLogger(__name__)

DEFAULT_MPP = 0.25  # Aperio 40x


class SlideBase:
    """Minimal interface used by the pipeline; implemented by OpenSlide and in-memory (test) backends."""

    mpp: float
    dimensions: tuple[int, int]
    level_downsamples: tuple[float, ...]

    def read_level0(self, x: int, y: int, w: int, h: int, level: int = 0) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def read_region_mpp(self, x0: float, y0: float, w_um: float, h_um: float, out_mpp: float) -> np.ndarray:
        """Read a region given its level-0 top-left (px) and physical size, resampled to ``out_mpp``.

        Out-of-bounds areas are filled with white.
        """
        down_wanted = out_mpp / self.mpp
        level = self.best_level(down_wanted)
        ds = self.level_downsamples[level]
        w0 = w_um / self.mpp
        h0 = h_um / self.mpp
        wl = max(1, int(round(w0 / ds)))
        hl = max(1, int(round(h0 / ds)))
        region = self.read_level0(int(round(x0)), int(round(y0)), wl, hl, level)
        out_w = max(1, int(round(w_um / out_mpp)))
        out_h = max(1, int(round(h_um / out_mpp)))
        if region.shape[1] != out_w or region.shape[0] != out_h:
            region = np.asarray(Image.fromarray(region).resize((out_w, out_h), Image.BILINEAR))
        return region

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def best_level(self, downsample: float) -> int:
        best = 0
        for i, d in enumerate(self.level_downsamples):
            if d <= downsample * 1.01:
                best = i
        return best

    def thumbnail(self, mpp: float) -> np.ndarray:
        w0, h0 = self.dimensions
        return self.read_region_mpp(0, 0, w0 * self.mpp, h0 * self.mpp, mpp)


class OpenSlideWSI(SlideBase):
    def __init__(self, path: str | Path, mpp_fallback: float = DEFAULT_MPP):
        import openslide

        self.path = str(path)
        self._s = openslide.OpenSlide(self.path)
        props = self._s.properties
        mpp = props.get(openslide.PROPERTY_NAME_MPP_X) or props.get("aperio.MPP")
        self.mpp = float(mpp) if mpp else mpp_fallback
        self.dimensions = self._s.dimensions
        self.level_downsamples = tuple(float(d) for d in self._s.level_downsamples)
        self.properties = dict(props)
        self.read_errors = 0
        self._lock = threading.Lock()

    MAX_FALLBACK_PX = 64_000_000

    def _reopen(self, broken) -> None:
        # OpenSlide handles are unusable after any read error; threads may race here, so only swap once
        import openslide

        with self._lock:
            if self._s is broken:
                self._s = openslide.OpenSlide(self.path)

    def read_level0(self, x: int, y: int, w: int, h: int, level: int = 0) -> np.ndarray:
        """Read ``(w, h)`` level-``level`` pixels at level-0 ``(x, y)``. A corrupt JPEG tile (seen in a few Aperio
        files) is re-read from a finer level and downsampled; if that also fails the region is returned white."""
        import openslide

        h_ = self._s
        try:
            img = h_.read_region((x, y), level, (w, h))
        except openslide.OpenSlideError as e:
            self._reopen(h_)
            with self._lock:
                self.read_errors += 1
                n = self.read_errors
            if n <= 5:
                log.warning("%s: unreadable region (%d,%d) level %d: %s", Path(self.path).name, x, y, level, e)
            return self._read_fallback(x, y, w, h, level)
        return self._to_rgb(img)

    def _read_fallback(self, x: int, y: int, w: int, h: int, level: int) -> np.ndarray:
        import openslide

        for finer in range(level - 1, -1, -1):
            f = self.level_downsamples[level] / self.level_downsamples[finer]
            fw, fh = int(round(w * f)), int(round(h * f))
            if fw * fh > self.MAX_FALLBACK_PX:
                break
            h_ = self._s
            try:
                img = self._to_rgb(h_.read_region((x, y), finer, (fw, fh)))
                return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
            except openslide.OpenSlideError:
                self._reopen(h_)
        return np.full((h, w, 3), 255, dtype=np.uint8)

    @staticmethod
    def _to_rgb(img) -> np.ndarray:
        arr = np.asarray(img)
        rgb = arr[..., :3].astype(np.float32)
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        # Composite transparent (out-of-slide) pixels on white.
        return (rgb * alpha + 255.0 * (1 - alpha)).astype(np.uint8)

    def close(self) -> None:
        self._s.close()


class ArraySlide(SlideBase):
    """In-memory slide used for tests and for small synthetic examples."""

    def __init__(self, image: np.ndarray, mpp: float = DEFAULT_MPP, n_levels: int = 3):
        self.levels = [image]
        for _ in range(n_levels - 1):
            prev = self.levels[-1]
            nxt = np.asarray(Image.fromarray(prev).resize((max(1, prev.shape[1] // 4), max(1, prev.shape[0] // 4))))
            self.levels.append(nxt)
        self.mpp = mpp
        self.dimensions = (image.shape[1], image.shape[0])
        self.level_downsamples = tuple(float(4**i) for i in range(n_levels))
        self.properties = {}

    def read_level0(self, x: int, y: int, w: int, h: int, level: int = 0) -> np.ndarray:
        ds = self.level_downsamples[level]
        img = self.levels[level]
        xl, yl = int(x / ds), int(y / ds)
        out = np.full((h, w, 3), 255, dtype=np.uint8)
        x1, y1 = max(xl, 0), max(yl, 0)
        x2, y2 = min(xl + w, img.shape[1]), min(yl + h, img.shape[0])
        if x2 > x1 and y2 > y1:
            out[y1 - yl : y2 - yl, x1 - xl : x2 - xl] = img[y1:y2, x1:x2]
        return out


def open_slide(path: str | Path) -> SlideBase:
    return OpenSlideWSI(path)


# --------------------------------------------------------------------------------------------- manifest


@dataclass
class SlideRecord:
    slide_uid: str
    slide_name: str
    path: str
    size_bytes: int
    fingerprint: str


def _fingerprint(path: str, size: int, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > 2 * chunk:
            f.seek(size - chunk)
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def find_slides(dirs: list[str], exclude_globs: list[str] | None = None, exts=(".svs",)) -> list[str]:
    """Find slides without following symlinked directories (Pipeline_New contains a self-symlink loop)."""
    exclude_globs = exclude_globs or []
    found = []
    for d in dirs:
        for root, subdirs, files in os.walk(d, followlinks=False):
            if any(fnmatch.fnmatch(root + "/", g) for g in exclude_globs):
                subdirs[:] = []
                continue
            for fn in files:
                if fn.lower().endswith(exts):
                    p = os.path.join(root, fn)
                    if any(fnmatch.fnmatch(p, g) for g in exclude_globs):
                        continue
                    found.append(p)
    return sorted(found)


def load_pseudonyms(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str)
    return dict(zip(df.slide_name, df.slide_uid))


def save_pseudonyms(mapping: dict[str, str], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"slide_name": list(mapping), "slide_uid": list(mapping.values())})
    df.to_csv(p, index=False)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def assign_pseudonyms(names: list[str], existing: dict[str, str]) -> dict[str, str]:
    """Stable random pseudonyms (S + 8 hex). Existing assignments are preserved."""
    mapping = dict(existing)
    used = set(mapping.values())
    for n in names:
        if n in mapping:
            continue
        while True:
            uid = "S" + secrets.token_hex(4)
            if uid not in used:
                break
        mapping[n] = uid
        used.add(uid)
    return mapping


def slide_metadata(path: str) -> dict:
    """Header-only metadata (no pixel reads, no associated images)."""
    meta: dict = {}
    try:
        s = OpenSlideWSI(path)
        p = s.properties
        meta.update(
            mpp=s.mpp,
            width=s.dimensions[0],
            height=s.dimensions[1],
            n_levels=len(s.level_downsamples),
            vendor=p.get("openslide.vendor"),
            objective_power=p.get("openslide.objective-power") or p.get("aperio.AppMag"),
            scan_date=p.get("aperio.Date"),
            scanner_id=p.get("aperio.ScanScope ID"),
            scan_profile=p.get("aperio.Parmset") or "standard",   # e.g. "Faintly Stained" scan setting
            readable=True,
        )
        s.close()
    except Exception as e:  # truncated / corrupt slides are recorded, not fatal
        meta.update(readable=False, error=str(e)[:200])
    return meta


def build_manifest(
    slide_dirs: list[str], exclude_globs: list[str], pseudonym_key: str, with_metadata: bool = True
) -> pd.DataFrame:
    paths = find_slides(slide_dirs, exclude_globs)
    rows = []
    seen: dict[str, str] = {}
    for p in paths:
        size = os.path.getsize(p)
        fp = _fingerprint(p, size)
        name = Path(p).stem
        dup_of = seen.get(fp)
        seen.setdefault(fp, name)
        rows.append({"slide_name": name, "path": p, "size_bytes": size, "fingerprint": fp, "duplicate_of": dup_of})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df.duplicate_of.isna()].drop(columns="duplicate_of").reset_index(drop=True)
    mapping = assign_pseudonyms(df.slide_name.tolist(), load_pseudonyms(pseudonym_key))
    save_pseudonyms(mapping, pseudonym_key)
    df.insert(0, "slide_uid", df.slide_name.map(mapping))
    if with_metadata:
        meta = pd.DataFrame([slide_metadata(p) for p in df.path])
        df = pd.concat([df, meta], axis=1)
        # Batch = physical scanner x scan profile (Aperio Parmset, which tracks stain intensity); this cohort has
        # 2 AT2 scanners and 3 profiles. Scan date alone is too fine-grained (a few slides per day).
        if "scanner_id" in df:
            df["scan_batch"] = (df["scanner_id"].fillna("unknown").astype(str) + "|"
                                + df["scan_profile"].fillna("standard").astype(str))
    return df


def attach_slide_status(df: pd.DataFrame, status_csv: str | None) -> pd.DataFrame:
    """Merge optional slide-level status (e.g. positive / negative / unknown) from a private CSV.

    The CSV (``slide_name,status``) lives under ``secure/`` because slide names are accession-like identifiers.
    Names are matched ignoring a trailing underscore (``123456_.svs`` <-> ``123456``).
    """
    df = df.copy()
    df["slide_status"] = "unknown"
    if not status_csv or not os.path.exists(status_csv) or df.empty:
        return df
    st = pd.read_csv(status_csv, dtype=str)
    m = dict(zip(st.slide_name.str.strip().str.rstrip("_"), st.status.str.strip().str.lower()))
    df["slide_status"] = df.slide_name.astype(str).str.rstrip("_").map(m).fillna("unknown")
    return df
