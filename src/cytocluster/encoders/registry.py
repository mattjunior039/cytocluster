"""Foundation-model encoder registry with a uniform interface.

Every encoder maps a normalised float tensor [B,3,S,S] to a dict of features:
  ``cls`` [B,D] (or global), ``patch`` [B,N,D] (ViTs only), ``last4`` [B,4D] (ViTs only)
and ``pool(feats, mode)`` gives the embedding for mode in {cls, mean, cls_mean, last4}.

Licences: UNI2-h, Virchow2 and CONCH (CC-BY-NC-ND) and Phikon-v2 (non-commercial) are inference-only here;
CytoFM is the SSL-adaptation target; H-optimus-0, DINOv2 and ResNet50 are Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
HOPT = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))


@dataclass
class EncoderInfo:
    name: str
    input_px: int
    mean: tuple
    std: tuple
    native_mpp: float          # resolution the model was pretrained at
    licence: str
    adaptable: bool            # may be used as SSL init for a model we fine-tune
    notes: str = ""
    extra: dict = field(default_factory=dict)


REGISTRY: dict[str, EncoderInfo] = {
    "cytofm": EncoderInfo("cytofm", 224, IMAGENET[0], IMAGENET[1], 0.25, "see CytoFM release", True,
                          "iBOT ViT-B/16 pretrained on cytology (teacher backbone)"),
    "uni2h": EncoderInfo("uni2h", 224, IMAGENET[0], IMAGENET[1], 0.5, "CC-BY-NC-ND 4.0 (gated)", False, "ViT-H/14 + 8 reg"),
    "virchow2": EncoderInfo("virchow2", 224, IMAGENET[0], IMAGENET[1], 0.5, "CC-BY-NC-ND 4.0 (gated)", False,
                            "ViT-H/14 + 4 reg; CLS+mean recommended"),
    "conch": EncoderInfo("conch", 448, CLIP[0], CLIP[1], 0.5, "CC-BY-NC-ND 4.0 (gated)", False,
                         "vision-language; enables zero-shot naming"),
    "phikon_v2": EncoderInfo("phikon_v2", 224, IMAGENET[0], IMAGENET[1], 0.5, "Owkin non-commercial", False, "ViT-L/16"),
    "h_optimus_0": EncoderInfo("h_optimus_0", 224, HOPT[0], HOPT[1], 0.5, "Apache-2.0", True, "ViT-g/14"),
    "dinov2_l": EncoderInfo("dinov2_l", 224, IMAGENET[0], IMAGENET[1], 0.0, "Apache-2.0", True, "natural-image baseline"),
    "resnet50": EncoderInfo("resnet50", 224, IMAGENET[0], IMAGENET[1], 0.0, "Apache-2.0", True, "ImageNet CNN baseline"),
}


# ------------------------------------------------------------------------------------------- CytoFM


def cytofm_state_dict(ckpt_path: str, which: str = "teacher") -> dict:
    """Extract an iBOT backbone state_dict compatible with timm ``vit_base_patch16_224``."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck[which] if which in ck else ck
    out = {}
    for k, v in sd.items():
        k2 = k
        for pre in ("module.", "backbone."):
            if k2.startswith(pre):
                k2 = k2[len(pre):]
        if k.startswith(("head.", "module.head.")) or k2.startswith("head.") or k2 == "masked_embed":
            continue
        out[k2] = v
    return out


def cytofm_head_state_dict(ckpt_path: str, which: str = "teacher") -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck[which]
    return {k.split("head.", 1)[1]: v for k, v in sd.items() if "head." in k}


def build_cytofm(ckpt_path: str | None):
    import timm

    m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, dynamic_img_size=True)
    if ckpt_path:
        sd = cytofm_state_dict(ckpt_path) if not str(ckpt_path).endswith(".safetensors") else _load_safetensors(ckpt_path)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"CytoFM key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return m


def _load_safetensors(p):
    from safetensors.torch import load_file

    return load_file(p)


# ------------------------------------------------------------------------------------------- wrapper


class TimmViT(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        self.npt = getattr(model, "num_prefix_tokens", 1)
        self._hook_out: list[torch.Tensor] = []
        blocks = getattr(model, "blocks", None)
        self._hooks = []
        if blocks is not None:
            for b in list(blocks)[-4:]:
                self._hooks.append(b.register_forward_hook(lambda _m, _i, o: self._hook_out.append(o)))

    def forward(self, x):
        self._hook_out = []
        t = self.m.forward_features(x)
        feats = {"cls": t[:, 0], "patch": t[:, self.npt:]}
        if self._hook_out:
            norm = self.m.norm
            feats["last4"] = torch.cat([norm(h)[:, 0] for h in self._hook_out[-4:]], dim=-1)
        return feats


class GlobalOnly(nn.Module):
    """Wraps a model that returns a single global vector (CNNs, CONCH image tower)."""

    def __init__(self, model, method: str | None = None, **kw):
        super().__init__()
        self.model = model
        self.method, self.kw = method, kw

    def forward(self, x):
        f = getattr(self.model, self.method) if self.method else self.model
        return {"cls": f(x, **self.kw)}


class HFViT(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        out = self.m(pixel_values=x, output_hidden_states=True)
        t = out.last_hidden_state
        hs = out.hidden_states[-4:]
        return {"cls": t[:, 0], "patch": t[:, 1:], "last4": torch.cat([h[:, 0] for h in hs], -1)}


def pool(feats: dict, mode: str) -> torch.Tensor:
    if "patch" not in feats or mode == "cls":
        return feats["cls"]
    if mode == "mean":
        return feats["patch"].mean(1)
    if mode == "cls_mean":
        return torch.cat([feats["cls"], feats["patch"].mean(1)], -1)
    if mode == "last4":
        return feats.get("last4", feats["cls"])
    raise ValueError(mode)


def build_encoder(name: str, cfg=None, checkpoint: str | None = None) -> tuple[nn.Module, EncoderInfo]:
    """Instantiate an encoder. ``checkpoint`` overrides weights (e.g. an SSL-adapted CytoFM)."""
    import timm

    info = REGISTRY[name]
    if name == "cytofm":
        path = checkpoint or (cfg.paths.cytofm_weights if cfg is not None else None)
        return TimmViT(build_cytofm(path)), info
    if name == "uni2h":
        kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                  mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                  act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        return TimmViT(timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)), info
    if name == "virchow2":
        m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=timm.layers.SwiGLUPacked,
                              act_layer=torch.nn.SiLU)
        return TimmViT(m), info
    if name == "h_optimus_0":
        m = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False)
        return TimmViT(m), info
    if name == "dinov2_l":
        m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
        return TimmViT(m), info
    if name == "resnet50":
        m = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0)
        return GlobalOnly(m), info
    if name == "phikon_v2":
        from transformers import AutoModel

        src = checkpoint or "owkin/phikon-v2"
        return HFViT(AutoModel.from_pretrained(src)), info
    if name == "conch":
        from conch.open_clip_custom import create_model_from_pretrained

        m, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint or "hf_hub:MahmoodLab/conch")
        # self.model keeps the full CLIP model for zero-shot text encoding (naming/zeroshot.py)
        return GlobalOnly(m, "encode_image", proj_contrast=False, normalize=False), info
    raise KeyError(f"unknown encoder {name}; options: {list(REGISTRY)}")
