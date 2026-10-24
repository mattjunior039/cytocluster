"""Small shared helpers: logging, seeding, devices, atomic parquet IO and run provenance."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOG = logging.getLogger("cytocluster")


def setup_logging(level: str = "INFO") -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    return LOG


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device(pref: str = "auto"):
    import torch

    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def atomic_write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp.parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def atomic_write_text(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # unique temp name: concurrent array tasks may write the same file
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def read_parquets(paths: list[Path] | Path, columns: list[str] | None = None) -> pd.DataFrame:
    if isinstance(paths, Path) and paths.is_dir():
        paths = sorted(paths.glob("*.parquet"))
    if isinstance(paths, Path):
        paths = [paths]
    frames = [pd.read_parquet(p, columns=columns) for p in paths]
    if not frames:
        return pd.DataFrame(columns=columns or [])
    return pd.concat(frames, ignore_index=True)


def git_sha() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=20
        ).decode().strip()
    except Exception:
        return "unknown"


def config_hash(cfg_yaml: str) -> str:
    return hashlib.sha1(cfg_yaml.encode()).hexdigest()[:10]


def write_run_manifest(out_dir: Path, step: str, cfg_yaml: str, extra: dict[str, Any] | None = None) -> Path:
    """Provenance record for every step invocation (git SHA, config, host, SLURM ids)."""
    manifest = {
        "step": step,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_sha": git_sha(),
        "config_hash": config_hash(cfg_yaml),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "argv": sys.argv,
    }
    if extra:
        manifest.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("SLURM_ARRAY_TASK_ID") or str(os.getpid())
    (out_dir / "_manifests").mkdir(exist_ok=True)
    atomic_write_text(cfg_yaml, out_dir / "_manifests" / f"{step}_{manifest['config_hash']}.yaml")
    p = out_dir / "_manifests" / f"{step}_{time.strftime('%Y%m%d-%H%M%S')}_{tag}.json"
    atomic_write_text(json.dumps(manifest, indent=2, default=str), p)
    return p


def array_slice(items: list, task_id: int | None = None, n_tasks: int | None = None) -> list:
    """Return the items handled by this SLURM array task (round-robin)."""
    if task_id is None:
        env = os.environ.get("SLURM_ARRAY_TASK_ID")
        task_id = int(env) if env is not None else None
    if n_tasks is None:
        env = os.environ.get("SLURM_ARRAY_TASK_COUNT")
        n_tasks = int(env) if env is not None else None
    if task_id is None or n_tasks is None:
        return items
    lo = int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
    return items[(task_id - lo) :: n_tasks]


def l2norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def load_l2norm(x: np.ndarray, chunk: int = 1_000_000, eps: float = 1e-8) -> np.ndarray:
    """float32, row-L2-normalised in-memory copy of ``x`` (e.g. a memmap) without a second full-size temporary."""
    out = np.empty(x.shape, np.float32)
    for s in range(0, len(x), chunk):
        b = np.asarray(x[s: s + chunk], dtype=np.float32)
        out[s: s + len(b)] = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return out
