"""Parsing QuPath GeoJSON annotations into a unified label table (level-0 pixel coordinates)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import shape

REGION_CLASS_HINTS = ("region", "bounding_box", "bbox", "roi", "area")


def _class_name(props: dict) -> str | None:
    c = props.get("classification")
    if isinstance(c, dict):
        return c.get("name")
    if isinstance(c, str):
        return c
    return props.get("name")


def parse_geojson(path: str | Path, slide_name: str | None = None, source: str = "geojson") -> pd.DataFrame:
    """One row per polygon: slide_name, label, centroid, bbox, area (px²), WKT polygon."""
    path = Path(path)
    data = json.loads(path.read_text())
    feats = data["features"] if isinstance(data, dict) and "features" in data else data
    if isinstance(feats, dict):
        feats = [feats]
    slide_name = slide_name or path.stem.split(".")[0]
    rows = []
    for i, f in enumerate(feats):
        geom = f.get("geometry")
        if not geom:
            continue
        try:
            g = shape(geom)
        except Exception:
            continue
        if g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        if g.geom_type != "Polygon":
            continue
        props = f.get("properties", {}) or {}
        label = (_class_name(props) or "unlabelled").strip().lower()
        minx, miny, maxx, maxy = g.bounds
        rows.append(
            {
                "source": source,
                "slide_name": slide_name,
                "ann_id": f"{slide_name}:{i}",
                "label_raw": label,
                "object_type": props.get("objectType", "annotation"),
                "cx": g.centroid.x,
                "cy": g.centroid.y,
                "x0": minx,
                "y0": miny,
                "x1": maxx,
                "y1": maxy,
                "area_px": g.area,
                "wkt": g.wkt,
            }
        )
    return pd.DataFrame(rows)


def load_label_dirs(dirs: list[str], source: str, mpp: float = 0.2521, max_cell_area_um2: float = 20000.0) -> pd.DataFrame:
    frames = []
    for d in dirs:
        p = Path(d)
        if not p.exists():
            continue
        for f in sorted(p.rglob("*.geojson")):
            if ".ipynb_checkpoints" in f.parts:
                continue
            frames.append(parse_geojson(f, source=source))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["area_um2"] = df.area_px * mpp * mpp
    is_region = df.label_raw.str.contains("|".join(REGION_CLASS_HINTS)) | (df.area_um2 > max_cell_area_um2)
    df["is_region"] = is_region
    return df


def harmonise(df: pd.DataFrame, taxonomy: dict, source: str) -> pd.Series:
    """Map raw labels of a given source to taxonomy ids (via ``maps_from``); unmapped -> NaN."""
    lut = {}
    for c in taxonomy.get("classes", []):
        for raw in (c.get("maps_from") or {}).get(source, []) or []:
            lut[_norm(str(raw))] = c["id"]
    return df.label_raw.astype(str).map(_norm).map(lut)


def _norm(s: str) -> str:
    import re

    return re.sub(r"[\s\-]+", "_", s.strip().lower()).replace("superficiel", "superficial")


def _name_key(name: str) -> str:
    return str(name).strip().strip("_")


def attach_slide_uids(df: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Map annotation file names to slide_uids. Names may differ from the slide file name by trailing
    underscores or by a descriptive prefix (``mul_NCseg_<slide>_``), so fall back to a unique ``_``-token match."""
    m = {_name_key(n): u for n, u in zip(manifest.slide_name.astype(str), manifest.slide_uid)}

    def lookup(name: str):
        k = _name_key(name)
        if k in m:
            return m[k]
        hits = {m[t] for t in k.split("_") if t in m}
        return hits.pop() if len(hits) == 1 else None

    df = df.copy()
    names = df.slide_name.astype(str)
    df["slide_uid"] = names.map({n: lookup(n) for n in names.unique()})
    return df


def match_labels_to_cells(labels: pd.DataFrame, cells: pd.DataFrame, max_dist_px: float = 40.0) -> pd.DataFrame:
    """Assign each labelled polygon to the detected cell whose polygon contains its centroid
    (or nearest centroid within ``max_dist_px``). Returns labels with ``cell_id``.

    GeoJSON labels are nucleus-sized while detections are whole cells, so containment of the
    label centroid in the cell polygon is the primary criterion.
    """
    from shapely import wkt as _wkt
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    out = labels.copy()
    out["cell_id"] = None
    for slide, lab in labels.groupby("slide_uid"):
        c = cells[cells.slide_uid == slide]
        if c.empty:
            continue
        polys = [_wkt.loads(w) for w in c.wkt] if "wkt" in c else None
        cent = c[["cx", "cy"]].to_numpy()
        tree = STRtree(polys) if polys else None
        for idx, r in lab.iterrows():
            pt = Point(r.cx, r.cy)
            hit = None
            if tree is not None:
                cand = tree.query(pt, predicate="within") if hasattr(tree, "query") else []
                cand = list(cand)
                if cand:
                    # smallest containing polygon
                    hit = min(cand, key=lambda j: polys[j].area)
            if hit is None:
                d = np.hypot(cent[:, 0] - r.cx, cent[:, 1] - r.cy)
                j = int(np.argmin(d))
                if d[j] <= max_dist_px:
                    hit = j
            if hit is not None:
                out.at[idx, "cell_id"] = c.iloc[hit].cell_id
    return out
