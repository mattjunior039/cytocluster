"""DINO + iBOT heads/losses and a masked forward for timm ViTs (continued pretraining from CytoFM)."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class IBOTHead(nn.Module):
    """iBOT shared head: one MLP, separate weight-normed prototypes for [CLS] (last_layer) and patches (last_layer2).
    Matches the CytoFM checkpoint layout so its teacher head can be loaded directly."""

    def __init__(self, in_dim=768, out_dim=8192, patch_out_dim=8192, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        self.last_layer2 = nn.utils.weight_norm(nn.Linear(bottleneck, patch_out_dim, bias=False))
        self.last_layer2.weight_g.data.fill_(1)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.normalize(self.mlp(tokens), dim=-1)
        return self.last_layer(x[:, 0]), self.last_layer2(x[:, 1:])


def vit_tokens(vit, x: torch.Tensor, mask: torch.Tensor | None = None, mask_token: torch.Tensor | None = None):
    """timm ViT forward returning normalised [CLS]+patch tokens; masked patches replaced by ``mask_token``."""
    t = vit.patch_embed(x)  # B,H,W,C (dynamic_img_size) or B,N,C
    if mask is not None:
        m = mask.view(t.shape[:-1]) if t.ndim == 4 else mask.flatten(1)
        t = torch.where(m.unsqueeze(-1), mask_token.to(t.dtype).expand_as(t), t)
    t = vit._pos_embed(t)
    t = vit.patch_drop(t)
    t = vit.norm_pre(t)
    t = vit.blocks(t)
    t = vit.norm(t)
    npt = getattr(vit, "num_prefix_tokens", 1)
    return torch.cat([t[:, :1], t[:, npt:]], 1)  # drop register tokens if any


class Student(nn.Module):
    def __init__(self, vit, head: IBOTHead):
        super().__init__()
        self.backbone, self.head = vit, head
        self.mask_token = nn.Parameter(torch.zeros(1, 1, vit.embed_dim))

    def forward(self, globals_: torch.Tensor, masks: torch.Tensor | None, locals_: torch.Tensor | None):
        g = vit_tokens(self.backbone, globals_, masks, self.mask_token)
        g_cls, g_patch = self.head(g)
        out = {"g_cls": g_cls, "g_patch": g_patch, "g_feat": g[:, 0]}
        if locals_ is not None and len(locals_):
            l_cls, _ = self.head(vit_tokens(self.backbone, locals_))
            out["l_cls"] = l_cls
        return out


class Teacher(nn.Module):
    def __init__(self, vit, head: IBOTHead):
        super().__init__()
        self.backbone, self.head = vit, head

    @torch.no_grad()
    def forward(self, globals_: torch.Tensor):
        g = vit_tokens(self.backbone, globals_)
        g_cls, g_patch = self.head(g)
        return {"g_cls": g_cls, "g_patch": g_patch}


def _all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t)
        t /= dist.get_world_size()
    return t


class DINOiBOTLoss(nn.Module):
    def __init__(self, out_dim: int, patch_out_dim: int, student_temp: float = 0.1, center_m: float = 0.9):
        super().__init__()
        self.st = student_temp
        self.cm = center_m
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.register_buffer("center2", torch.zeros(1, 1, patch_out_dim))

    def forward(self, s: dict, t: dict, masks: torch.Tensor, n_global: int, teacher_temp: float):
        B = t["g_cls"].shape[0] // n_global
        t_cls = F.softmax((t["g_cls"] - self.center) / teacher_temp, -1).chunk(n_global)
        s_cls = [x / self.st for x in s["g_cls"].chunk(n_global)]
        if "l_cls" in s:
            s_cls += [x / self.st for x in s["l_cls"].chunk(s["l_cls"].shape[0] // B)]
        dino, n = 0.0, 0
        for iq, q in enumerate(t_cls):
            for v, sv in enumerate(s_cls):
                if v == iq:
                    continue
                dino = dino + torch.sum(-q * F.log_softmax(sv, -1), -1).mean()
                n += 1
        dino = dino / max(n, 1)
        # iBOT: masked patch prediction against the teacher's unmasked patch tokens (same view)
        tp = F.softmax((t["g_patch"] - self.center2) / teacher_temp, -1)
        sp = F.log_softmax(s["g_patch"] / self.st, -1)
        m = masks.flatten(1).float()
        per = torch.sum(-tp * sp, -1)
        denom = m.sum(1).clamp(min=1.0)
        has = (m.sum(1) > 0).float()
        ibot = ((per * m).sum(1) / denom * has).sum() / has.sum().clamp(min=1.0)
        self.update_center(t["g_cls"], t["g_patch"])
        return dino, ibot

    @torch.no_grad()
    def update_center(self, t_cls, t_patch):
        c = _all_reduce_mean(t_cls.mean(0, keepdim=True).float())
        self.center.mul_(self.cm).add_(c * (1 - self.cm))
        c2 = _all_reduce_mean(t_patch.mean((0, 1), keepdim=True).float())
        self.center2.mul_(self.cm).add_(c2 * (1 - self.cm))


def koleo_loss(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Kozachenko-Leonenko entropy regulariser (DINOv2): spreads [CLS] features in a batch."""
    x = F.normalize(x.float(), dim=-1)
    with torch.no_grad():  # nearest neighbour index only (as in DINOv2); keeps autograd away from in-place ops
        sim = x @ x.T
        sim.fill_diagonal_(-2.0)
        nn_idx = sim.argmax(1)
    d = F.pairwise_distance(x, x[nn_idx], eps=eps)
    return -torch.log(d + eps).mean()
