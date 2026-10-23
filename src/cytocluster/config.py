"""Configuration loading (OmegaConf YAML + dotlist overrides) with automatic data-root detection."""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "default.yaml"

# Same storage seen from the HPC and from the Mac SMB mount.
ROOT_CANDIDATES = (
    "/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill",
    "/dartfs-hpc/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill",
    "/Volumes/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill",
    "/Volumes/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill",
)


def detect_root() -> str:
    env = os.environ.get("CYTOCLUSTER_ROOT")
    if env:
        return env
    for cand in ROOT_CANDIDATES:
        if os.path.isdir(cand):
            return cand
    # Fall back to the parent of the repository (the repo lives inside the root folder).
    return str(PACKAGE_ROOT.parent)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.load(DEFAULT_CONFIG)
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if cfg.paths.root in (None, "auto"):
        cfg.paths.root = detect_root()
    OmegaConf.resolve(cfg)
    return cfg


def outputs_dir(cfg: DictConfig, *parts: str, create: bool = True) -> Path:
    p = Path(cfg.paths.outputs).joinpath(*parts)
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def to_yaml(cfg: DictConfig) -> str:
    return OmegaConf.to_yaml(cfg)
