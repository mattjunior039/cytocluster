"""CONCH zero-shot pre-naming of clusters (suggestions shown to the pathologist, never used as ground truth)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import yaml


def load_prompts(taxonomy_path: str) -> dict[str, list[str]]:
    tax = yaml.safe_load(open(taxonomy_path))
    return {c["id"]: c["prompts"] for c in tax["classes"] if c.get("prompts")}


def conch_tokenize(tokenizer, texts: list[str]) -> torch.Tensor:
    """``conch.open_clip_custom.tokenize`` without ``batch_encode_plus`` (removed in transformers 5).
    Context is 128 tokens; the last is reserved for <cls>, so encode 127 and pad one placeholder."""
    ids = tokenizer(list(texts), max_length=127, add_special_tokens=True, return_token_type_ids=False,
                    truncation=True, padding="max_length", return_tensors="pt")["input_ids"]
    return torch.nn.functional.pad(ids, (0, 1), value=tokenizer.pad_token_id)


@torch.no_grad()
def text_embeddings(clip_model, prompts: dict[str, list[str]], device: str) -> tuple[list[str], torch.Tensor]:
    from conch.open_clip_custom import get_tokenizer

    tok = get_tokenizer()
    names, embs = [], []
    for cid, ps in prompts.items():
        t = conch_tokenize(tok, ps).to(device)
        e = clip_model.encode_text(t)
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        embs.append(torch.nn.functional.normalize(e, dim=-1))
        names.append(cid)
    return names, torch.stack(embs)


@torch.no_grad()
def image_embeddings(clip_model, x: torch.Tensor, device: str) -> torch.Tensor:
    return clip_model.encode_image(x.to(device), proj_contrast=True, normalize=True)


def name_clusters(img_emb: np.ndarray, clusters: np.ndarray, class_names: list[str], text_emb: np.ndarray,
                  logit_scale: float = 100.0, top: int = 3, debias: bool = True) -> pd.DataFrame:
    """Average per-cell softmax over classes within each cluster (more robust than centroid matching).

    Out of domain, one prompt can out-score all others on every cell (CLIP prior bias). With ``debias`` each
    class similarity is z-scored over the sampled cells, so names mean "most unusually similar to this cluster
    relative to the dataset". The raw (biased) top-1 is kept as ``raw_name1``/``raw_p1``."""

    def _softmax(L):
        L = L - L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)

    S = img_emb @ text_emb.T
    P_raw = _softmax(logit_scale * S)
    P = _softmax((S - S.mean(0)) / (S.std(0) + 1e-6)) if debias else P_raw
    rows = []
    for c in np.unique(clusters):
        m = clusters == c
        p, pr = P[m].mean(0), P_raw[m].mean(0)
        o = np.argsort(-p)[:top]
        rows.append({"cluster": c, **{f"name{i + 1}": class_names[j] for i, j in enumerate(o)},
                     **{f"p{i + 1}": float(p[j]) for i, j in enumerate(o)},
                     "raw_name1": class_names[int(pr.argmax())], "raw_p1": float(pr.max())})
    return pd.DataFrame(rows)
