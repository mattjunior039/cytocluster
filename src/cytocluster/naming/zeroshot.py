"""CONCH zero-shot pre-naming of clusters (suggestions shown to the pathologist, never used as ground truth)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import yaml


def load_prompts(taxonomy_path: str) -> dict[str, list[str]]:
    tax = yaml.safe_load(open(taxonomy_path))
    return {c["id"]: c["prompts"] for c in tax["classes"] if c.get("prompts")}


@torch.no_grad()
def text_embeddings(clip_model, prompts: dict[str, list[str]], device: str) -> tuple[list[str], torch.Tensor]:
    from conch.open_clip_custom import get_tokenizer, tokenize

    tok = get_tokenizer()
    names, embs = [], []
    for cid, ps in prompts.items():
        t = tokenize(texts=ps, tokenizer=tok).to(device)
        e = clip_model.encode_text(t)
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        embs.append(torch.nn.functional.normalize(e, dim=-1))
        names.append(cid)
    return names, torch.stack(embs)


@torch.no_grad()
def image_embeddings(clip_model, x: torch.Tensor, device: str) -> torch.Tensor:
    return clip_model.encode_image(x.to(device), proj_contrast=True, normalize=True)


def name_clusters(img_emb: np.ndarray, clusters: np.ndarray, class_names: list[str], text_emb: np.ndarray,
                  logit_scale: float = 100.0, top: int = 3) -> pd.DataFrame:
    """Average per-cell softmax over classes within each cluster (more robust than centroid matching)."""
    logits = logit_scale * img_emb @ text_emb.T
    logits -= logits.max(1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(1, keepdims=True)
    rows = []
    for c in np.unique(clusters):
        p = P[clusters == c].mean(0)
        o = np.argsort(-p)[:top]
        rows.append({"cluster": c, **{f"name{i + 1}": class_names[j] for i, j in enumerate(o)},
                     **{f"p{i + 1}": float(p[j]) for i, j in enumerate(o)}})
    return pd.DataFrame(rows)
