"""Image helpers for the review app: "cell only" crops (the detection polygon mask applied to the crop)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

BG = (250, 250, 250)


def cell_only(jpg: bytes, mask_png: bytes, dilate_px: int = 3, fit: bool = False, pad: float = 0.12,
              max_zoom: float = 3.0, quality: int = 90) -> bytes:
    """The crop with everything outside the cell's polygon (grown by ``dilate_px`` and feathered) set to a neutral
    background. ``fit`` also crops to the cell and scales it up to the crop size (cell size is no longer comparable
    between images)."""
    im = Image.open(io.BytesIO(jpg)).convert("RGB")
    m = Image.open(io.BytesIO(mask_png)).convert("L")
    if m.size != im.size:
        m = m.resize(im.size, Image.NEAREST)
    if dilate_px > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * int(dilate_px) + 1))
    a = m.filter(ImageFilter.GaussianBlur(1.0))
    out = Image.composite(im, Image.new("RGB", im.size, BG), a)
    if fit:
        ys, xs = np.nonzero(np.asarray(m) > 0)
        if len(xs):
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            side = max(max(im.size) / max_zoom, (1 + 2 * pad) * max(xs.max() - xs.min(), ys.max() - ys.min()))
            box = (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(cx + side / 2)), int(round(cy + side / 2)))
            src = out.crop((max(0, box[0]), max(0, box[1]), min(im.width, box[2]), min(im.height, box[3])))
            canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), BG)   # out-of-crop area = background
            canvas.paste(src, (max(0, -box[0]), max(0, -box[1])))
            out = canvas.resize(im.size, Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
