"""Continued DINO+iBOT pretraining on curated cervical cells, initialised from the CytoFM teacher.

Resumable (SLURM time limits/preemption), DDP-ready (torchrun), early-stopped on an in-domain kNN probe.
Exports the best teacher backbone as safetensors for ``embed.checkpoint``.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from cytocluster.encoders.registry import build_cytofm, cytofm_head_state_dict
from cytocluster.ssl.augment import MultiCrop, block_mask
from cytocluster.ssl.model import DINOiBOTLoss, IBOTHead, Student, Teacher, koleo_loss

log = logging.getLogger(__name__)


def cosine(step: int, total: int, start: float, end: float, warmup: int = 0, warm_start: float = 0.0) -> float:
    if step < warmup:
        return warm_start + (start - warm_start) * step / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * min(p, 1.0)))


class SSLDataset(Dataset):
    def __init__(self, index: pd.DataFrame, aug: MultiCrop):
        self.index, self.aug = index.reset_index(drop=True), aug
        self._reader = None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        from cytocluster.store.crops import CropReader

        if self._reader is None:
            self._reader = CropReader(self.index.iloc[:0])
        img = self._reader.get(self.index.iloc[i], "jpg")
        return self.aug(img)


def make_collate(n_local: int, patch: int, gpx: int, mim_ratio, mask_prob: float = 0.5):
    grid = gpx // patch

    def collate(batch):
        B = len(batch)
        g = torch.cat([torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch])])
        loc = (torch.cat([torch.stack([b[2 + j] for b in batch]) for j in range(n_local)])
               if n_local else torch.zeros(0))
        masks = []
        for _ in range(2 * B):
            if np.random.rand() < mask_prob:
                masks.append(block_mask(grid, np.random.uniform(*mim_ratio)))
            else:
                masks.append(torch.zeros(grid, grid, dtype=torch.bool))
        return g, loc, torch.stack(masks)

    return collate


def param_groups(model: Student, base_lr: float, layer_decay: float, n_layers: int):
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("backbone."):
            nn_ = n[len("backbone."):]
            if nn_.startswith("blocks."):
                lid = int(nn_.split(".")[1]) + 1
            elif nn_.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token")):
                lid = 0
            else:
                lid = n_layers + 1
        elif n == "mask_token":
            lid = 0
        else:
            lid = n_layers + 1
        no_wd = p.ndim == 1 or n.endswith((".bias", "cls_token", "pos_embed", "mask_token", "reg_token"))
        scale = layer_decay ** (n_layers + 1 - lid)
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr_scale": scale, "wd_scale": 0.0 if no_wd else 1.0}
        groups[key]["params"].append(p)
    return list(groups.values())


@torch.no_grad()
def knn_probe(backbone, eval_index: pd.DataFrame, device, fov_um: float = 64.0) -> float:
    from cytocluster.embed.extract import CropDataset, embed_dataset
    from cytocluster.encoders.registry import REGISTRY, TimmViT
    from cytocluster.eval.probe import knn_eval

    was = backbone.training
    enc = TimmViT(backbone)
    ds = CropDataset(eval_index, REGISTRY["cytofm"], fov_um)
    X = embed_dataset(enc, ds, ["cls_mean"], str(device), 256, 4, "none", True)["cls_mean"]
    for h in enc._hooks:
        h.remove()
    backbone.train(was)
    groups = eval_index["group"].astype(str).to_numpy() if "group" in eval_index else None
    return float(knn_eval(X, eval_index.label.astype(str).to_numpy(), groups, ks=(20,))["knn20_bacc"])


def train(cfg, train_index: pd.DataFrame, out_dir: str, eval_index: pd.DataFrame | None = None, max_steps: int | None = None):
    s = cfg.ssl
    ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank = 0
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.run.seed + rank)

    ck_path = cfg.paths.cytofm_weights if s.init == "cytofm" else None
    vit = build_cytofm(ck_path)
    vit.set_grad_checkpointing(False)
    head = IBOTHead(vit.embed_dim, s.out_dim, s.patch_out_dim)
    if ck_path:
        hs = cytofm_head_state_dict(ck_path)
        missing, unexpected = head.load_state_dict(hs, strict=False)
        log.info("loaded CytoFM teacher head (missing=%d unexpected=%d)", len(missing), len(unexpected))
    student = Student(vit, head)
    # weight-normed layers do not support deepcopy -> rebuild and copy state
    t_vit = build_cytofm(None)
    t_vit.load_state_dict(vit.state_dict())
    t_head = IBOTHead(vit.embed_dim, s.out_dim, s.patch_out_dim)
    t_head.load_state_dict(head.state_dict())
    teacher = Teacher(t_vit, t_head)
    if ck_path:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        me = ck.get("student", {}).get("module.backbone.masked_embed")
        if me is not None:
            student.mask_token.data.copy_(me.view_as(student.mask_token))
    for p in teacher.parameters():
        p.requires_grad = False
    student.to(device)
    teacher.to(device)
    loss_fn = DINOiBOTLoss(s.out_dim, s.patch_out_dim, s.student_temp).to(device)
    if ck_path and "ibot_loss" in ck:
        il = ck["ibot_loss"]
        if "center" in il:
            loss_fn.center.copy_(il["center"].view_as(loss_fn.center))
        if "center2" in il:
            loss_fn.center2.copy_(il["center2"].view_as(loss_fn.center2))
    s_model = torch.nn.parallel.DistributedDataParallel(student, device_ids=[device.index]) if ddp else student

    n_layers = len(vit.blocks)
    groups = param_groups(student, s.lr, s.layer_decay, n_layers)
    opt = torch.optim.AdamW(groups, lr=s.lr, betas=(0.9, 0.999))
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not bf16)
    amp_dtype = torch.bfloat16 if bf16 else torch.float16

    aug = MultiCrop(s.global_crop_px, s.local_crop_px, s.global_scale, s.local_scale, s.n_local,
                    fov_px=int(round(cfg.embed.fov_um * 1.25 / (cfg.crops.fov_um / cfg.crops.out_px))))
    ds = SSLDataset(train_index, aug)
    sampler = DistributedSampler(ds, shuffle=True) if ddp else None
    world = dist.get_world_size() if ddp else 1
    bs = max(1, s.batch_size // world)
    dl = DataLoader(ds, batch_size=bs, shuffle=sampler is None, sampler=sampler, num_workers=cfg.run.num_workers,
                    drop_last=True, pin_memory=device.type == "cuda", persistent_workers=cfg.run.num_workers > 0,
                    collate_fn=make_collate(s.n_local, 16, s.global_crop_px, s.mim_ratio))
    if len(dl) == 0:
        raise ValueError(f"{len(ds)} training cells < per-rank batch size {bs}")

    step, best, bad = 0, -1.0, 0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict(st["student"])
        teacher.load_state_dict(st["teacher"])
        opt.load_state_dict(st["opt"])
        loss_fn.load_state_dict(st["loss"])
        step, best, bad = st["step"], st.get("best", -1.0), st.get("bad", 0)
        log.info("resumed from step %d", step)
    total = int(max_steps or s.total_steps)
    logf = open(out / "train_log.csv", "a", newline="")
    writer = csv.writer(logf)
    epoch = 0
    t0 = time.time()
    while step < total:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for g, loc, masks in dl:
            if step >= total:
                break
            lr = cosine(step, total, s.lr, s.min_lr, s.warmup_steps)
            wd = cosine(step, total, s.weight_decay[1], s.weight_decay[0])  # increases 0.04 -> 0.2
            wd = s.weight_decay[0] + s.weight_decay[1] - wd
            mom = cosine(step, total, s.teacher_momentum[1], s.teacher_momentum[0])
            mom = s.teacher_momentum[0] + s.teacher_momentum[1] - mom
            for pg in opt.param_groups:
                pg["lr"] = lr * pg["lr_scale"]
                pg["weight_decay"] = wd * pg["wd_scale"]
            g, loc, masks = g.to(device, non_blocking=True), loc.to(device, non_blocking=True), masks.to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                t_out = teacher(g)
                s_out = s_model(g, masks, loc if loc.numel() else None)
                dino, ibot = loss_fn(s_out, t_out, masks, 2, s.teacher_temp)
                kl = koleo_loss(s_out["g_feat"][: g.shape[0] // 2])
                loss = dino + ibot + s.koleo_weight * kl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            if step < s.freeze_last_layer_steps:
                for n, p in student.named_parameters():
                    if "last_layer" in n:
                        p.grad = None
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for ps, pt in zip(student.backbone.parameters(), teacher.backbone.parameters()):
                    pt.mul_(mom).add_(ps.detach(), alpha=1 - mom)
                for ps, pt in zip(student.head.parameters(), teacher.head.parameters()):
                    pt.mul_(mom).add_(ps.detach(), alpha=1 - mom)
            step += 1
            if rank == 0 and step % 50 == 0:
                writer.writerow([step, float(loss), float(dino), float(ibot), float(kl), lr, wd, mom, time.time() - t0])
                logf.flush()
                log.info("step %d loss %.4f (dino %.4f ibot %.4f koleo %.4f) lr %.2e", step, loss, dino, ibot, kl, lr)
            if rank == 0 and step % s.ckpt_every == 0:
                _save(ckpt, student, teacher, opt, loss_fn, step, best, bad)
            if rank == 0 and eval_index is not None and step % s.eval_every == 0:
                score = knn_probe(teacher.backbone, eval_index, device, cfg.embed.fov_um)
                writer.writerow([step, "eval_knn20_bacc", score])
                logf.flush()
                log.info("step %d eval kNN20 bAcc %.4f (best %.4f)", step, score, best)
                if score > best:
                    best, bad = score, 0
                    _export_backbone(teacher.backbone, out / "best_backbone.safetensors")
                else:
                    bad += 1
                    if bad >= s.early_stop_patience:
                        log.info("early stopping at step %d", step)
                        step = total
                        break
        epoch += 1
    if rank == 0:
        _save(ckpt, student, teacher, opt, loss_fn, step, best, bad)
        _export_backbone(teacher.backbone, out / "last_backbone.safetensors")
        if eval_index is not None and best < 0:
            best = knn_probe(teacher.backbone, eval_index, device, cfg.embed.fov_um)
            _export_backbone(teacher.backbone, out / "best_backbone.safetensors")
    logf.close()
    if ddp:
        dist.destroy_process_group()
    return {"steps": step, "best_eval": best}


def _save(path: Path, student, teacher, opt, loss_fn, step, best, bad):
    tmp = path.with_suffix(".tmp")
    torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(), "opt": opt.state_dict(),
                "loss": loss_fn.state_dict(), "step": step, "best": best, "bad": bad}, tmp)
    os.replace(tmp, path)


def _export_backbone(backbone, path: Path):
    from safetensors.torch import save_file

    sd = {k: v.detach().cpu().contiguous() for k, v in backbone.state_dict().items()}
    tmp = str(path) + ".tmp"
    save_file(sd, tmp)
    os.replace(tmp, path)
