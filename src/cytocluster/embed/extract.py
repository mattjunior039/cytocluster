"""Embedding extraction from the crop store (or any image list) with FOV control and rotation TTA."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cytocluster.encoders.registry import EncoderInfo, pool

log = logging.getLogger(__name__)


def fov_crop(img: np.ndarray, crop_mpp: float, fov_um: float) -> np.ndarray:
    """Centre-crop a stored crop (at ``crop_mpp``) to ``fov_um``. Pads with white if the stored FOV is smaller."""
    h, w = img.shape[:2]
    side = int(round(fov_um / crop_mpp))
    if side >= min(h, w):
        if side == min(h, w):
            return img
        pad = (side - min(h, w)) // 2 + 1
        img = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
        h, w = img.shape[:2]
    y0, x0 = (h - side) // 2, (w - side) // 2
    return img[y0: y0 + side, x0: x0 + side]


def to_tensor(img: np.ndarray, info: EncoderInfo) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
    if t.shape[-1] != info.input_px:
        t = F.interpolate(t[None], size=(info.input_px, info.input_px), mode="bilinear", antialias=True,
                          align_corners=False)[0]
    mean = torch.tensor(info.mean).view(3, 1, 1)
    std = torch.tensor(info.std).view(3, 1, 1)
    return (t - mean) / std


class CropDataset(Dataset):
    """Reads crops from the tar-shard store (``index`` rows) or from file paths (column ``path``)."""

    def __init__(self, index: pd.DataFrame, info: EncoderInfo, fov_um: float, crop_mpp: float | None = None,
                 path_mpp: float | None = None):
        self.index = index.reset_index(drop=True)
        self.info, self.fov_um = info, fov_um
        self.crop_mpp, self.path_mpp = crop_mpp, path_mpp
        self._reader = None

    def __len__(self):
        return len(self.index)

    def _img(self, r) -> tuple[np.ndarray, float]:
        if "shard" in self.index.columns:
            if self._reader is None:
                from cytocluster.store.crops import CropReader

                self._reader = CropReader(self.index.iloc[:0])
            return self._reader.get(r, "jpg"), self.crop_mpp or float(r.crop_mpp)
        from PIL import Image

        img = np.asarray(Image.open(r.path).convert("RGB"))
        mpp = self.path_mpp or (float(r.mpp) if hasattr(r, "mpp") else 0.25)
        return img, mpp

    def __getitem__(self, i):
        r = self.index.iloc[i]
        img, mpp = self._img(r)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, -1)
        img = img[..., :3]
        if self.fov_um:
            img = fov_crop(img, mpp, self.fov_um)
        return to_tensor(img, self.info), i


def tta_views(x: torch.Tensor, mode: str) -> list[torch.Tensor]:
    if mode in (None, "none"):
        return [x]
    views = [torch.rot90(x, k, dims=(-2, -1)) for k in range(4)]
    if mode == "rot4flip":
        views += [v.flip(-1) for v in views]
    return views


@torch.no_grad()
def embed_dataset(model: torch.nn.Module, ds: Dataset, poolings: list[str], device: str, batch_size: int = 256,
                  num_workers: int = 8, tta: str = "none", fp16: bool = True) -> dict[str, np.ndarray]:
    """Returns {pooling: float32 [N, D]} (rows aligned with the dataset)."""
    model = model.to(device).eval()
    dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, shuffle=False,
                    pin_memory=device == "cuda", persistent_workers=num_workers > 0)
    out: dict[str, list] = {p: [] for p in poolings}
    use_amp = fp16 and device == "cuda"
    n_done = 0
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        acc: dict[str, torch.Tensor] = {}
        views = tta_views(x, tta)
        for v in views:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                feats = model(v)
            for p in poolings:
                e = pool(feats, p).float()
                acc[p] = acc[p] + e if p in acc else e
        for p in poolings:
            out[p].append((acc[p] / len(views)).cpu().numpy().astype(np.float32))
        n_done += len(x)
        if (n_done // batch_size) % 100 == 0:
            log.info("embedded %d/%d", n_done, len(ds))
    return {p: np.concatenate(v) if v else np.zeros((0, 0), np.float32) for p, v in out.items()}


def embed_resumable(run, n: int, part_dir, chunk: int) -> np.ndarray:
    """``run(rows) -> [len(rows), D]`` over ``range(n)`` in chunks saved under ``part_dir``, so a preempted or
    timed-out job resumes from the last finished chunk. Parts are float16 (what is stored anyway)."""
    import json
    import shutil
    from pathlib import Path

    part_dir = Path(part_dir)
    spec = {"n": int(n), "chunk": int(chunk)}
    sp = part_dir / "spec.json"
    if part_dir.exists() and (not sp.exists() or json.loads(sp.read_text()) != spec):
        shutil.rmtree(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(spec))
    parts = []
    for i, lo in enumerate(range(0, n, chunk)):
        f = part_dir / f"{i:05d}.npy"
        if f.exists():
            log.info("resume: chunk %d (rows %d-%d) already embedded", i, lo, min(lo + chunk, n))
        else:
            X = run(np.arange(lo, min(lo + chunk, n))).astype(np.float16)
            tmp = part_dir / f".{i:05d}.tmp.npy"
            np.save(tmp, X)
            tmp.rename(f)
        parts.append(f)
    if not parts:
        return np.zeros((0, 0), np.float16)
    return np.concatenate([np.load(f) for f in parts])


def save_embeddings(path: str, cell_ids: list[str], emb: np.ndarray, meta: dict | None = None) -> None:
    """Embeddings are stored as float16 .npy + aligned parquet of ids (fast mmap loading)."""
    import json
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(p) + ".npy", emb.astype(np.float16))
    pd.DataFrame({"cell_id": cell_ids}).to_parquet(str(p) + ".ids.parquet", index=False)
    if meta:
        Path(str(p) + ".json").write_text(json.dumps(meta, indent=2, default=str))


def load_embeddings(path: str, mmap: bool = True) -> tuple[pd.Series, np.ndarray]:
    emb = np.load(str(path) + ".npy", mmap_mode="r" if mmap else None)
    ids = pd.read_parquet(str(path) + ".ids.parquet").cell_id
    return ids, emb
