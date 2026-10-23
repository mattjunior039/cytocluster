"""Cytology-specific multi-crop augmentations for DINO/iBOT continued pretraining.

Cell-centred crops (the target cell stays in view), 90° rotations + flips (cells have no canonical orientation),
HED stain jitter (scanner/stain variation) and mild colour jitter. No grayscale/solarize: Papanicolaou colour
(cyanophilic vs orangeophilic cytoplasm) is diagnostically meaningful.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F

# Ruifrok & Johnston H&E-DAB stain matrix (rows = stains, cols = RGB OD)
_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=np.float32)
_HED /= np.linalg.norm(_HED, axis=1, keepdims=True)
_HED_INV = np.linalg.inv(_HED)


def hed_jitter(img: np.ndarray, sigma: float = 0.05, bias: float = 0.02) -> np.ndarray:
    od = -np.log((img.astype(np.float32) + 1.0) / 256.0)
    c = od.reshape(-1, 3) @ _HED_INV
    alpha = 1 + np.random.uniform(-sigma, sigma, 3).astype(np.float32)
    beta = np.random.uniform(-bias, bias, 3).astype(np.float32)
    c = c * alpha + beta
    od2 = (c @ _HED).reshape(od.shape)
    return np.clip(256.0 * np.exp(-od2) - 1.0, 0, 255).astype(np.uint8)


def _rrc_params(h: int, w: int, scale, ratio=(3 / 4, 4 / 3), centre_bias: float = 0.15):
    area = h * w
    for _ in range(10):
        a = area * random.uniform(*scale)
        r = math.exp(random.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw, ch = int(round(math.sqrt(a * r))), int(round(math.sqrt(a / r)))
        if 0 < cw <= w and 0 < ch <= h:
            # keep the crop centre near the cell (image centre)
            cx = w / 2 + random.uniform(-centre_bias, centre_bias) * w
            cy = h / 2 + random.uniform(-centre_bias, centre_bias) * h
            x0 = int(np.clip(cx - cw / 2, 0, w - cw))
            y0 = int(np.clip(cy - ch / 2, 0, h - ch))
            return y0, x0, ch, cw
    s = min(h, w)
    return (h - s) // 2, (w - s) // 2, s, s


class MultiCrop:
    def __init__(self, global_px=224, local_px=96, global_scale=(0.4, 1.0), local_scale=(0.08, 0.4), n_local=8,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), fov_px: int | None = None):
        self.gp, self.lp = global_px, local_px
        self.gs, self.ls, self.nl = tuple(global_scale), tuple(local_scale), n_local
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.fov_px = fov_px

    def _view(self, t: torch.Tensor, size: int, scale, blur_p: float) -> torch.Tensor:
        _, h, w = t.shape
        y0, x0, ch, cw = _rrc_params(h, w, scale)
        v = t[:, y0: y0 + ch, x0: x0 + cw]
        v = F.interpolate(v[None], size=(size, size), mode="bilinear", antialias=True, align_corners=False)[0]
        v = torch.rot90(v, random.randint(0, 3), dims=(1, 2))
        if random.random() < 0.5:
            v = v.flip(2)
        # mild colour jitter
        if random.random() < 0.8:
            b = 1 + random.uniform(-0.2, 0.2)
            c = 1 + random.uniform(-0.2, 0.2)
            m = v.mean()
            v = ((v - m) * c + m) * b
            s = 1 + random.uniform(-0.1, 0.1)
            g = v.mean(0, keepdim=True)
            v = (v - g) * s + g
        if random.random() < blur_p:
            k = 5
            sig = random.uniform(0.1, 1.5)
            x = torch.arange(k) - k // 2
            ker = torch.exp(-(x.float() ** 2) / (2 * sig * sig))
            ker = (ker / ker.sum()).view(1, 1, 1, k).repeat(3, 1, 1, 1)
            v = F.conv2d(F.pad(v[None], (k // 2, k // 2, 0, 0), mode="reflect"), ker, groups=3)
            v = F.conv2d(F.pad(v, (0, 0, k // 2, k // 2), mode="reflect"), ker.transpose(2, 3), groups=3)[0]
        v = v.clamp(0, 1)
        return (v - self.mean) / self.std

    def __call__(self, img: np.ndarray) -> list[torch.Tensor]:
        if self.fov_px and self.fov_px < min(img.shape[:2]):
            h, w = img.shape[:2]
            y0, x0 = (h - self.fov_px) // 2, (w - self.fov_px) // 2
            img = img[y0: y0 + self.fov_px, x0: x0 + self.fov_px]
        if random.random() < 0.8:
            img = hed_jitter(img)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        views = [self._view(t, self.gp, self.gs, 1.0), self._view(t, self.gp, self.gs, 0.1)]
        views += [self._view(t, self.lp, self.ls, 0.5) for _ in range(self.nl)]
        return views


def block_mask(grid: int, ratio: float, min_block: int = 4) -> torch.Tensor:
    """iBOT/BEiT-style block-wise mask of ~``ratio`` of a grid x grid patch map."""
    mask = torch.zeros(grid, grid, dtype=torch.bool)
    target = int(round(ratio * grid * grid))
    tries = 0
    while mask.sum() < target and tries < 100:
        tries += 1
        a = random.uniform(min_block, max(min_block, target - mask.sum().item()))
        r = math.exp(random.uniform(math.log(0.3), math.log(1 / 0.3)))
        h = int(round(math.sqrt(a * r)))
        w = int(round(math.sqrt(a / r)))
        if h < 1 or w < 1 or h > grid or w > grid:
            continue
        y = random.randint(0, grid - h)
        x = random.randint(0, grid - w)
        mask[y: y + h, x: x + w] = True
    return mask
