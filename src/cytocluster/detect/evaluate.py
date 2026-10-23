"""Detector evaluation against partial ground-truth polygons (cx_20260513 QuPath annotations).

GT is partial (only squamous cells, and not every one), so precision is computed only inside the annotated area
(union of buffered GT polygons) and is a lower bound: unannotated inflammatory cells count as false positives.
cx_20260513 ``squamous`` GT are axis-aligned boxes; when GT is rectangular, predictions are compared by their
bounding boxes (a cell outline vs its box has IoU well below 1 even when perfect).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from shapely import wkt as _wkt
from shapely.ops import unary_union
from shapely.strtree import STRtree


def match(pred_polys: list, gt_polys: list, iou_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy one-to-one matching by IoU. Returns (gt_matched_pred_idx[-1], gt_iou, pred_matched mask)."""
    gt_match = np.full(len(gt_polys), -1)
    gt_iou = np.zeros(len(gt_polys))
    pred_used = np.zeros(len(pred_polys), dtype=bool)
    if not pred_polys or not gt_polys:
        return gt_match, gt_iou, pred_used
    tree = STRtree(pred_polys)
    pairs = []
    for g, gp in enumerate(gt_polys):
        for p in tree.query(gp):
            p = int(p)
            inter = gp.intersection(pred_polys[p]).area
            if inter > 0:
                pairs.append((inter / (gp.area + pred_polys[p].area - inter), g, p))
    for iou, g, p in sorted(pairs, reverse=True):
        if gt_match[g] >= 0 or pred_used[p]:
            continue
        if iou >= iou_thr:
            gt_match[g] = p
            gt_iou[g] = iou
            pred_used[p] = True
    return gt_match, gt_iou, pred_used


def _is_box(g, tol: float = 0.02) -> bool:
    return g.area > 0 and abs(g.envelope.area - g.area) / g.area < tol


def evaluate_slide(pred: pd.DataFrame, gt: pd.DataFrame, iou_thrs=(0.3, 0.5), region_buffer_px: float = 200.0,
                   box_mode: str = "auto") -> dict:
    """box_mode: "auto" compares bounding boxes when >=90% of GT polygons are boxes; "box" / "poly" force it."""
    pp = [_wkt.loads(w) for w in pred.wkt] if len(pred) else []
    gp = [_wkt.loads(w) for w in gt.wkt]
    use_box = box_mode == "box" or (box_mode == "auto" and gp and np.mean([_is_box(g) for g in gp]) >= 0.9)
    if use_box:
        pp = [p.envelope for p in pp]
    region = unary_union([g.buffer(region_buffer_px) for g in gp]) if gp else None
    in_region = [p for p in pp if region is not None and region.contains(p.centroid)]
    out = {"n_gt": len(gp), "n_pred_in_region": len(in_region), "box_iou": bool(use_box)}
    for thr in iou_thrs:
        gm, giou, used = match(in_region, gp, thr)
        tp = int((gm >= 0).sum())
        rec = tp / max(len(gp), 1)
        prec = tp / max(len(in_region), 1)
        out[f"recall@{thr}"] = rec
        out[f"precision@{thr}"] = prec
        out[f"f1@{thr}"] = 2 * prec * rec / max(prec + rec, 1e-9)
        out[f"mean_iou_tp@{thr}"] = float(giou[gm >= 0].mean()) if tp else 0.0
    # centroid hit: GT centroid inside any predicted polygon
    if pp:
        tree = STRtree(pp)
        hits = sum(1 for g in gp if len(tree.query(g.centroid, predicate="within")) > 0)
    else:
        hits = 0
    out["centroid_recall"] = hits / max(len(gp), 1)
    return out


def gt_tiles(gt: pd.DataFrame, tile0: float, margin0: float = 256.0) -> pd.DataFrame:
    """Level-0 tile origins covering the GT annotations (to evaluate without detecting whole slides)."""
    cells = set()
    for cx, cy in zip(gt.cx, gt.cy):
        for x in range(int((cx - margin0) // tile0), int((cx + margin0) // tile0) + 1):
            for y in range(int((cy - margin0) // tile0), int((cy + margin0) // tile0) + 1):
                cells.add((x, y))
    return pd.DataFrame([(x * tile0, y * tile0) for x, y in sorted(cells) if x >= 0 and y >= 0], columns=["x0", "y0"])


def render_overlay(slide, pred: pd.DataFrame, gt: pd.DataFrame, out_png, size0: int = 2048, scale: float = 0.5) -> None:
    """Draw GT (green) and predicted (red) outlines on the level-0 window around the densest GT spot."""
    from PIL import Image, ImageDraw
    from shapely.geometry import box as _box

    c = gt[["cx", "cy"]].to_numpy(float)
    d2 = ((c[:, None] - c[None]) ** 2).sum(-1)
    cx, cy = c[(d2 < (size0 / 3) ** 2).sum(1).argmax()]
    x0, y0 = max(int(cx - size0 / 2), 0), max(int(cy - size0 / 2), 0)
    img = Image.fromarray(slide.read_level0(x0, y0, size0, size0)).resize((int(size0 * scale),) * 2)
    dr = ImageDraw.Draw(img)

    def draw(wkts, color, width):
        for w in wkts:
            g = _wkt.loads(w)
            if g.is_empty or not g.intersects(_box(x0, y0, x0 + size0, y0 + size0)):
                continue
            for p in getattr(g, "geoms", [g]):
                dr.line([((x - x0) * scale, (y - y0) * scale) for x, y in p.exterior.coords], fill=color, width=width)

    draw(gt.wkt, (0, 200, 0), 3)
    if len(pred):
        draw(pred.wkt, (230, 0, 0), 1)
    img.save(out_png)
