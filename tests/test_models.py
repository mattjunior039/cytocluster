import numpy as np
import pandas as pd
import pytest
import torch
from conftest import CYTOFM

from cytocluster.encoders.registry import TimmViT, build_cytofm, pool


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    return build_cytofm(None).eval()


def test_timm_wrapper_features(vit):
    enc = TimmViT(vit)
    with torch.no_grad():
        f = enc(torch.randn(2, 3, 224, 224))
        g = enc(torch.randn(1, 3, 160, 160))       # dynamic image size
    assert f["cls"].shape == (2, 768) and f["patch"].shape == (2, 196, 768) and f["last4"].shape == (2, 3072)
    assert g["patch"].shape == (1, 100, 768)
    assert pool(f, "cls_mean").shape == (2, 1536)
    for h in enc._hooks:
        h.remove()


@pytest.mark.skipif(CYTOFM is None, reason="CytoFM checkpoint not available")
def test_cytofm_checkpoint_loads_strictly():
    from cytocluster.encoders.registry import cytofm_head_state_dict
    from cytocluster.ssl.model import IBOTHead

    m = build_cytofm(CYTOFM)   # raises on any key mismatch
    assert m.embed_dim == 768
    head = IBOTHead(768, 8192, 8192)
    missing, unexpected = head.load_state_dict(cytofm_head_state_dict(CYTOFM), strict=False)
    assert not missing and not unexpected


def test_multicrop_and_masks():
    from cytocluster.ssl.augment import MultiCrop, block_mask

    img = np.random.default_rng(0).integers(0, 255, (336, 336, 3), dtype=np.uint8)
    v = MultiCrop(224, 96, n_local=3, fov_px=320)(img)
    assert len(v) == 5 and v[0].shape == (3, 224, 224) and v[-1].shape == (3, 96, 96)
    m = block_mask(14, 0.4)
    assert 0.25 < m.float().mean() < 0.6


def test_ssl_step_reduces_nothing_nan(vit):
    from cytocluster.ssl.model import DINOiBOTLoss, IBOTHead, Student, Teacher, koleo_loss
    from cytocluster.ssl.train import make_collate

    torch.manual_seed(0)
    head = IBOTHead(768, 64, 64, hidden=128, bottleneck=32)
    st = Student(vit.train(), head)
    t_vit = build_cytofm(None)
    t_vit.load_state_dict(vit.state_dict())
    t_head = IBOTHead(768, 64, 64, hidden=128, bottleneck=32)
    t_head.load_state_dict(head.state_dict())
    te = Teacher(t_vit, t_head)
    loss_fn = DINOiBOTLoss(64, 64)
    batch = [[torch.randn(3, 224, 224), torch.randn(3, 224, 224), torch.randn(3, 96, 96)] for _ in range(2)]
    g, loc, masks = make_collate(1, 16, 224, (0.2, 0.4), mask_prob=1.0)(batch)
    assert g.shape == (4, 3, 224, 224) and loc.shape == (2, 3, 96, 96) and masks.shape == (4, 14, 14)
    with torch.no_grad():
        t_out = te(g)
    s_out = st(g, masks, loc)
    dino, ibot = loss_fn(s_out, t_out, masks, 2, 0.07)
    loss = dino + ibot + 0.1 * koleo_loss(s_out["g_feat"][:2])
    assert torch.isfinite(loss)
    loss.backward()
    assert st.backbone.blocks[0].attn.qkv.weight.grad is not None
    assert st.mask_token.grad is not None and st.mask_token.grad.abs().sum() > 0


def test_ssl_train_loop(tmp_path, cfg, synthetic):
    """Two optimisation steps end-to-end through the real data path (crop shards -> MultiCrop -> DDP-free loop)."""
    from conftest import ThresholdBackend

    from cytocluster.detect.run import detect_slide
    from cytocluster.ssl.train import train
    from cytocluster.store.crops import write_slide_crops

    slide, _ = synthetic
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg).head(8)
    idx = write_slide_crops(slide, cells, tmp_path / "crops", cfg, prefix="Stest0001")
    for k, v in {"init": "random", "out_dim": 64, "patch_out_dim": 64, "warmup_steps": 1, "total_steps": 2,
                 "freeze_last_layer_steps": 1, "ckpt_every": 1, "eval_every": 2}.items():
        cfg.ssl[k] = v
    ev = idx.assign(label=np.where(cells.area_um2.to_numpy() > cells.area_um2.median(), "A", "B"), group="g")
    res = train(cfg, idx, str(tmp_path / "ssl"), eval_index=ev, max_steps=2)
    assert res["steps"] == 2 and 0 <= res["best_eval"] <= 1
    for f in ["checkpoint.pt", "last_backbone.safetensors", "best_backbone.safetensors"]:
        assert (tmp_path / "ssl" / f).exists()
    # adapted backbone loads back through the encoder registry
    from cytocluster.encoders.registry import build_encoder

    enc, _ = build_encoder("cytofm", cfg, checkpoint=str(tmp_path / "ssl" / "best_backbone.safetensors"))
    with torch.no_grad():
        assert enc(torch.randn(1, 3, 224, 224))["cls"].shape == (1, 768)
    # resume continues from the checkpoint instead of restarting
    res2 = train(cfg, idx, str(tmp_path / "ssl"), max_steps=3)
    assert res2["steps"] == 3


def test_embed_dataset_shapes(tmp_path, cfg, synthetic, vit):
    from conftest import ThresholdBackend

    from cytocluster.detect.run import detect_slide
    from cytocluster.embed.extract import CropDataset, embed_dataset, load_embeddings, save_embeddings
    from cytocluster.encoders.registry import REGISTRY
    from cytocluster.store.crops import write_slide_crops

    slide, _ = synthetic
    cells = detect_slide(slide, "Stest0001", [ThresholdBackend()], cfg).head(6)
    idx = write_slide_crops(slide, cells, tmp_path / "crops", cfg, prefix="Stest0001")
    ds = CropDataset(idx, REGISTRY["cytofm"], 64.0)
    out = embed_dataset(TimmViT(vit), ds, ["cls", "cls_mean"], "cpu", 4, 0, "flip", False)
    assert out["cls"].shape == (6, 768) and out["cls_mean"].shape == (6, 1536)
    save_embeddings(str(tmp_path / "e.npy"), idx.cell_id.tolist(), out["cls"])
    ids, X = load_embeddings(str(tmp_path / "e.npy"))
    assert list(ids) == idx.cell_id.tolist() and np.allclose(X, out["cls"], atol=1e-2)
    assert isinstance(ids, pd.Series)


def test_embed_resumable(tmp_path):
    from cytocluster.embed.extract import embed_resumable

    full = np.arange(23 * 4, dtype=np.float32).reshape(23, 4)
    calls = []

    def run(rows, fail_at=None):
        calls.append(int(rows[0]))
        if fail_at is not None and rows[0] >= fail_at:
            raise RuntimeError("preempted")
        return full[rows]

    d = tmp_path / "S1.part"
    with pytest.raises(RuntimeError):
        embed_resumable(lambda r: run(r, fail_at=10), 23, d, 5)
    assert calls == [0, 5, 10] and len(list(d.glob("0*.npy"))) == 2
    calls.clear()
    X = embed_resumable(run, 23, d, 5)
    assert calls == [10, 15, 20]  # finished chunks are not recomputed
    assert X.dtype == np.float16 and np.array_equal(X, full.astype(np.float16))
    calls.clear()
    embed_resumable(run, 23, d, 7)  # different chunking -> stale parts discarded
    assert calls == [0, 7, 14, 21]
