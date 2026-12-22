"""Lazy access to per-slide embeddings (``<dir>/<slide_uid>.npy`` + ``.ids.parquet``), so cohort-scale stages
read only the rows they need (a subsample) or one slide at a time instead of materialising every cell.

Several directories = equal-weight concatenation of per-encoder L2-normalised embeddings (rows matched on cell_id).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from cytocluster.utils.common import l2norm


def _read_rows(arr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``arr[rows]`` as float32, reading a memmap in sorted order (sequential I/O)."""
    if len(rows) == len(arr) and (len(rows) == 0 or (rows[0] == 0 and (np.diff(rows) == 1).all())):
        return np.asarray(arr, np.float32)
    order = np.argsort(rows, kind="stable")
    out = np.empty((len(rows), arr.shape[1]), np.float32)
    out[order] = arr[rows[order]]
    return out


class SlideEmbeddings:
    def __init__(self, dirs: list[Path]):
        self.dirs = [Path(d) for d in dirs]
        uids = [{f.name.split(".")[0] for f in d.glob("*.ids.parquet")} for d in self.dirs]
        self.uids = sorted(set.intersection(*uids)) if uids else []
        if not self.uids:
            raise FileNotFoundError(f"no slides embedded in all of {[str(d) for d in self.dirs]}")
        self._pos: list[list[np.ndarray]] = []  # per slide, per dir: row positions of the common cells
        cells = []
        for uid in self.uids:
            ids = [pd.Index(pd.read_parquet(d / f"{uid}.ids.parquet").cell_id) for d in self.dirs]
            keep = ids[0]
            if all(i.equals(keep) for i in ids[1:]):   # usual case: every encoder embedded the same crop index
                self._pos.append([np.arange(len(keep))] * len(ids))
            else:                                       # hash joins (np.isin on string ids is ~quadratic)
                for i in ids[1:]:
                    keep = keep[keep.isin(i)]
                self._pos.append([i.get_indexer(keep) for i in ids])
            keep = keep.to_numpy()
            cells.append(pd.DataFrame({"cell_id": keep, "slide_uid": uid}))
        self.cells = pd.concat(cells, ignore_index=True)
        self.offsets = np.r_[0, np.cumsum([len(p[0]) for p in self._pos])]
        self.dims = [self._mmap(0, k).shape[1] for k in range(len(self.dirs))]

    def __len__(self) -> int:
        return len(self.cells)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self), sum(self.dims)

    def _mmap(self, j: int, k: int) -> np.ndarray:
        return np.load(self.dirs[k] / f"{self.uids[j]}.npy", mmap_mode="r")

    def _rows(self, j: int, local: np.ndarray) -> np.ndarray:
        parts = [_read_rows(self._mmap(j, k), self._pos[j][k][local]) for k in range(len(self.dirs))]
        return parts[0] if len(parts) == 1 else np.concatenate([l2norm(p) for p in parts], axis=1)

    def slide(self, j: int) -> np.ndarray:
        return self._rows(j, np.arange(self.offsets[j + 1] - self.offsets[j]))

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        """(global start row, float32 embeddings) per slide."""
        for j in range(len(self.uids)):
            yield int(self.offsets[j]), self.slide(j)

    def take(self, rows) -> np.ndarray:
        """float32 embeddings of global ``rows`` (any order), reading only those rows."""
        rows = np.asarray(rows, np.int64)
        out = np.empty((len(rows), self.shape[1]), np.float32)
        slide_of = np.searchsorted(self.offsets, rows, side="right") - 1
        for j in np.unique(slide_of):
            m = np.flatnonzero(slide_of == j)
            out[m] = self._rows(j, rows[m] - self.offsets[j])
        return out
