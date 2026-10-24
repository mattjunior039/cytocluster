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


def _softmax(L: np.ndarray) -> np.ndarray:
    L = L - L.max(1, keepdims=True)
    P = np.exp(L)
    return P / P.sum(1, keepdims=True)


def class_probs(S: np.ndarray, ref: np.ndarray | None = None, logit_scale: float = 100.0,
                debias: bool = True) -> np.ndarray:
    """Per-cell class probabilities from image-text similarities ``S``. Debiased: each class similarity is
    z-scored with the statistics of ``ref`` (default ``S``), the dataset sample the names are relative to."""
    if not debias:
        return _softmax(logit_scale * S)
    ref = S if ref is None else ref
    return _softmax((S - ref.mean(0)) / (ref.std(0) + 1e-6))


def name_clusters(img_emb: np.ndarray, clusters: np.ndarray, class_names: list[str], text_emb: np.ndarray,
                  logit_scale: float = 100.0, top: int = 3, debias: bool = True) -> pd.DataFrame:
    """Average per-cell softmax over classes within each cluster (more robust than centroid matching).

    Out of domain, one prompt can out-score all others on every cell (CLIP prior bias). With ``debias`` each
    class similarity is z-scored over the sampled cells, so names mean "most unusually similar to this cluster
    relative to the dataset". The raw (biased) top-1 is kept as ``raw_name1``/``raw_p1``."""
    S = img_emb @ text_emb.T
    P_raw = class_probs(S, logit_scale=logit_scale, debias=False)
    P = class_probs(S, debias=True) if debias else P_raw
    rows = []
    for c in np.unique(clusters):
        m = clusters == c
        p, pr = P[m].mean(0), P_raw[m].mean(0)
        o = np.argsort(-p)[:top]
        rows.append({"cluster": c, **{f"name{i + 1}": class_names[j] for i, j in enumerate(o)},
                     **{f"p{i + 1}": float(p[j]) for i, j in enumerate(o)},
                     "raw_name1": class_names[int(pr.argmax())], "raw_p1": float(pr.max())})
    return pd.DataFrame(rows)


def validate_zeroshot(img_emb: np.ndarray, labels: pd.Series, class_names: list[str], text_emb: np.ndarray,
                      ref_emb: np.ndarray, logit_scale: float = 100.0) -> dict:
    """Check the suggestions against proxy labels before showing them to a reviewer.

    AUROC of the summed probability of the abnormal classes (abnormal vs benign proxy labels) and of the HSIL
    class (HSIL vs the rest), for the debiased probabilities that the names use and for the raw ones."""
    from sklearn.metrics import roc_auc_score

    from cytocluster.eval.clusters import is_abnormal

    S, S_ref = img_emb @ text_emb.T, ref_emb @ text_emb.T
    ab = is_abnormal(pd.Series(class_names)).to_numpy()
    y_ab = is_abnormal(labels.reset_index(drop=True)).to_numpy()
    y_hs = labels.reset_index(drop=True).str.contains("hsil", case=False).to_numpy()
    hs = [i for i, c in enumerate(class_names) if "hsil" in c.lower()]
    out: dict = {"n_labelled": int(len(labels)), "n_abnormal": int(y_ab.sum()), "n_hsil": int(y_hs.sum())}
    for kind, P in (("debiased", class_probs(S, S_ref)), ("raw", class_probs(S, logit_scale=logit_scale, debias=False))):
        if 0 < y_ab.sum() < len(y_ab) and ab.any():
            out[f"auroc_abnormal_{kind}"] = float(roc_auc_score(y_ab, P[:, ab].sum(1)))
        if 0 < y_hs.sum() < len(y_hs) and hs:
            out[f"auroc_hsil_{kind}"] = float(roc_auc_score(y_hs, P[:, hs].sum(1)))
    return out
