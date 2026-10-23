"""Geometry helpers: mask -> polygon, cross-tile de-duplication (greedy polygon NMS)."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree


def mask_to_polygon(mask: np.ndarray, simplify: float = 1.0) -> Polygon | None:
    from skimage import measure

    if mask.sum() < 3:
        return None
    padded = np.pad(mask.astype(np.uint8), 1)
    contours = measure.find_contours(padded, 0.5)
    if not contours:
        return None
    c = max(contours, key=len) - 1  # remove padding offset
    if len(c) < 4:
        return None
    poly = Polygon(c[:, ::-1])  # (row, col) -> (x, y)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)
    if simplify:
        poly = poly.simplify(simplify, preserve_topology=True)
    return poly if (poly.geom_type == "Polygon" and not poly.is_empty) else None


def instance_masks_to_polygons(labels: np.ndarray, simplify: float = 1.0) -> list[tuple[int, Polygon]]:
    from scipy import ndimage as ndi

    out = []
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        sub = labels[sl] == i
        p = mask_to_polygon(sub, simplify)
        if p is None:
            continue
        from shapely.affinity import translate

        out.append((i, translate(p, xoff=sl[1].start, yoff=sl[0].start)))
    return out


def polygon_nms(
    polys: list[Polygon], scores: np.ndarray, iou_thr: float = 0.3, contain_thr: float = 0.7, priority: np.ndarray | None = None
) -> np.ndarray:
    """Greedy NMS on polygons. Suppresses a candidate if IoU > ``iou_thr`` or if it is mostly contained
    (intersection / smaller area > ``contain_thr``) in an already-kept polygon. Returns kept indices.

    ``priority`` (higher first) lets one backend win ties (e.g. YOLO over Cellpose in ensemble mode).
    """
    n = len(polys)
    if n == 0:
        return np.zeros(0, dtype=int)
    scores = np.asarray(scores, dtype=float)
    key = scores if priority is None else priority * 10.0 + scores
    order = np.argsort(-key, kind="stable")
    tree = STRtree(polys)
    areas = np.array([p.area for p in polys])
    suppressed = np.zeros(n, dtype=bool)
    keep = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        pi = polys[i]
        for j in tree.query(pi):
            j = int(j)
            if j == i or suppressed[j]:
                continue
            inter = pi.intersection(polys[j]).area
            if inter <= 0:
                continue
            iou = inter / (areas[i] + areas[j] - inter)
            if iou > iou_thr or inter / min(areas[i], areas[j]) > contain_thr:
                suppressed[j] = True
    return np.array(sorted(keep), dtype=int)
