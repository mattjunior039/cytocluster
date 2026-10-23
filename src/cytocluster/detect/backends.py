"""Detector backends. Each returns, per tile, a list of (polygon in tile-px coords, score, class_name)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon


@dataclass
class Detection:
    poly: Polygon
    score: float
    cls: str
    backend: str


class YoloBackend:
    """Ultralytics YOLOv8-seg. The fold-2 model was trained on squamous cells only (1024 px, 0.25 mpp)."""

    name = "yolo"

    def __init__(self, weights: str, conf: float = 0.15, iou: float = 0.5, imgsz: int = 1024, device=None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.kw = dict(conf=conf, iou=iou, imgsz=imgsz, retina_masks=True, verbose=False)
        if device is not None:
            self.kw["device"] = device

    def __call__(self, tiles: list[np.ndarray]) -> list[list[Detection]]:
        # ultralytics treats numpy input as BGR
        results = self.model.predict([t[..., ::-1].copy() for t in tiles], **self.kw)
        out = []
        for r in results:
            dets = []
            if r.masks is not None:
                names = r.names
                for xy, conf, cls in zip(r.masks.xy, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                    if len(xy) < 4:
                        continue
                    p = Polygon(xy)
                    if not p.is_valid:
                        p = p.buffer(0)
                        if p.geom_type == "MultiPolygon":
                            p = max(p.geoms, key=lambda g: g.area)
                    if p.is_empty or p.geom_type != "Polygon":
                        continue
                    dets.append(Detection(p.simplify(1.0), float(conf), str(names[int(cls)]), self.name))
            out.append(dets)
        return out


class CellposeBackend:
    """Generalist whole-cell segmentation (catches inflammatory/glandular cells YOLO was not trained on).

    Runs at ``run_mpp`` (coarser than the detection tile) for speed; polygons are mapped back.
    Supports Cellpose v3 (``Cellpose(model_type=...)``) and v4 (``CellposeModel(pretrained_model='cpsam')``).
    """

    name = "cellpose"

    def __init__(self, model: str = "cyto3", diameter_um: float = 30.0, tile_mpp: float = 0.25, run_mpp: float = 0.5,
                 flow_threshold: float = 0.4, cellprob_threshold: float = 0.0, gpu: bool = True):
        from cellpose import models

        self.scale = tile_mpp / run_mpp
        self.diameter = diameter_um / run_mpp
        self.kw = dict(flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold)
        if hasattr(models, "Cellpose") and model != "cpsam":
            self.model = models.Cellpose(gpu=gpu, model_type=model)
            self.kw["channels"] = [0, 0]
        else:
            self.model = models.CellposeModel(gpu=gpu, pretrained_model=model)

    def __call__(self, tiles: list[np.ndarray]) -> list[list[Detection]]:
        from PIL import Image
        from shapely.affinity import scale as shp_scale

        from cytocluster.detect.geometry import instance_masks_to_polygons

        small = []
        for t in tiles:
            h, w = t.shape[:2]
            small.append(np.asarray(Image.fromarray(t).resize((int(w * self.scale), int(h * self.scale)), Image.BILINEAR)))
        res = self.model.eval(small, diameter=self.diameter, **self.kw)
        masks = res[0]
        out = []
        inv = 1.0 / self.scale
        for m in masks:
            dets = []
            for _, p in instance_masks_to_polygons(np.asarray(m)):
                p = shp_scale(p, xfact=inv, yfact=inv, origin=(0, 0))
                dets.append(Detection(p, 0.5, "cell", self.name))
            out.append(dets)
        return out


def build_backends(cfg, device=None) -> list:
    d = cfg.detect
    names = ["yolo", "cellpose"] if d.backend == "ensemble" else [d.backend]
    out = []
    for n in names:
        if n == "yolo":
            out.append(YoloBackend(cfg.paths.yolo_weights, d.yolo.conf, d.yolo.iou, d.yolo.imgsz, device))
        elif n == "cellpose":
            c = d.cellpose
            out.append(CellposeBackend(c.model, c.diameter_um, d.target_mpp, c.get("run_mpp", 0.5), c.flow_threshold,
                                       c.cellprob_threshold, gpu=device != "cpu"))
        else:
            raise ValueError(f"unknown detector backend {n}")
    return out
