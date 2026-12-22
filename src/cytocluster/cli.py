"""``cytocluster`` command line. Every command takes ``--config`` and ``-o key=value`` overrides.

Per-slide commands (qc, detect, crops, morph, embed) process ``array_slice(slides)`` so the same command
can run as a SLURM array job; finished slides are skipped unless ``--force``.

Output layout (``paths.outputs`` = <project>/outputs/<run.tag>):
  manifest/manifest.parquet        qc/<uid>.parquet            detect/<uid>.parquet
  crops/<uid>/*.tar + crops/<uid>.index.parquet                morph/<uid>.parquet
  labels/proxy.parquet             bench/...                   ssl/...
  embed/<name>/<uid>.npy|.ids.parquet                          batch/<name>/{Z.npy,cells.parquet,model.pkl}
  cluster/{cells,stability,sweep}.parquet                      rare/rare.parquet
  naming/names.parquet             review/bundle/ + review.sqlite                 propagate/labels.parquet
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from cytocluster.config import load_config, outputs_dir, propagate_dir, review_db, to_yaml
from cytocluster.utils.common import (
    array_slice,
    atomic_write_parquet,
    atomic_write_text,
    get_device,
    load_l2norm,
    read_parquets,
    seed_everything,
    setup_logging,
    write_run_manifest,
)

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
log = logging.getLogger("cytocluster.cli")

ConfigOpt = typer.Option(None, "--config", "-c", help="YAML merged over configs/default.yaml")
OverOpt = typer.Option(None, "--override", "-o", help="dotlist override, e.g. -o run.tag=pilot")
ForceOpt = typer.Option(False, "--force", help="recompute outputs that already exist")


# ----------------------------------------------------------------------------- helpers
def _setup(step: str, config, overrides, **extra):
    setup_logging(os.environ.get("CYTOCLUSTER_LOG", "INFO"))
    cfg = load_config(config, overrides)
    seed_everything(int(cfg.run.seed))
    out = outputs_dir(cfg)
    write_run_manifest(out, step, to_yaml(cfg), extra or None)
    return cfg, out


def _manifest(cfg) -> pd.DataFrame:
    p = outputs_dir(cfg, "manifest") / "manifest.parquet"
    if not p.exists():
        raise typer.BadParameter(f"{p} missing: run `cytocluster manifest` first")
    return pd.read_parquet(p)


def _slides(cfg, require: str | None = None) -> pd.DataFrame:
    """Readable slides for this array task (optionally only those with ``outputs/<require>/<uid>.parquet``)."""
    m = _manifest(cfg)
    if "readable" in m:
        m = m[m.readable.fillna(False).astype(bool)]
    if cfg.slides.include:
        m = m[m.slide_uid.isin(list(cfg.slides.include))]
    if cfg.slides.limit:
        m = m.iloc[: int(cfg.slides.limit)]
    if require:
        d = outputs_dir(cfg, require)
        m = m[[(d / f"{u}.parquet").exists() or (d / f"{u}.index.parquet").exists() for u in m.slide_uid]]
    rows = array_slice(list(m.itertuples(index=False)))
    log.info("%d slides for this task", len(rows))
    return pd.DataFrame(rows, columns=m.columns)


def _crop_index(cfg, uids=None) -> pd.DataFrame:
    d = outputs_dir(cfg, "crops")
    files = sorted(d.glob("*.index.parquet"))
    if uids is not None:
        keep = set(uids)
        files = [f for f in files if f.name.split(".")[0] in keep]
    return read_parquets(files)


def _embed_name(cfg) -> str:
    return cfg.embed.get("name") or (cfg.embed.encoder + ("-adapted" if cfg.embed.checkpoint else ""))


def _load_slide_embeddings(cfg, name: str):
    """Lazy per-slide embeddings (``SlideEmbeddings``); ``a+b`` = per-encoder L2-normalised concatenation."""
    from cytocluster.embed.access import SlideEmbeddings

    try:
        return SlideEmbeddings([outputs_dir(cfg, "embed", n) for n in name.split("+")])
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e)) from e


def _batch_outputs(cfg, name: str | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    d = outputs_dir(cfg, "batch", name or _embed_name(cfg))
    return pd.read_parquet(d / "cells.parquet"), np.load(d / "Z.npy", mmap_mode="r")


def _taxonomy_path(cfg) -> str:
    p = Path(cfg.naming.conch_prompts)
    if not p.is_absolute():
        from cytocluster.config import PACKAGE_ROOT

        p = PACKAGE_ROOT / p
    return str(p)


def _done(path: Path, force: bool) -> bool:
    if path.exists() and not force:
        log.info("skip (exists): %s", path)
        return True
    return False


# ----------------------------------------------------------------------------- stage 0: data
@app.command()
def info(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Show resolved paths and which outputs exist."""
    setup_logging("WARNING")
    cfg = load_config(config, overrides)
    typer.echo(f"root     : {cfg.paths.root}\noutputs  : {cfg.paths.outputs}")
    for k in ("cytofm_weights", "yolo_weights", "public_pngs"):
        typer.echo(f"{k:9s}: {cfg.paths[k]}  [{'ok' if os.path.exists(cfg.paths[k]) else 'MISSING'}]")
    out = Path(cfg.paths.outputs)
    if out.exists():
        for d in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith("_")):
            typer.echo(f"  {d.name:10s} {sum(1 for _ in d.iterdir())} entries")


@app.command()
def manifest(config: str = ConfigOpt, overrides: list[str] = OverOpt, metadata: bool = True):
    """Find slides, drop byte-identical duplicates, assign pseudonymous slide_uids, read header metadata."""
    from cytocluster.io.slides import attach_slide_status, build_manifest

    cfg, out = _setup("manifest", config, overrides)
    key = Path(cfg.paths.pseudonym_key)
    key.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(key.parent, 0o700)
    df = build_manifest(list(cfg.paths.slide_dirs), list(cfg.paths.slide_exclude_globs), str(key), metadata)
    df = attach_slide_status(df, cfg.paths.get("slide_status"))
    p = atomic_write_parquet(df, outputs_dir(cfg, "manifest") / "manifest.parquet")
    n_bad = int((~df.readable.astype(bool)).sum()) if "readable" in df else 0
    typer.echo(f"{len(df)} unique slides ({n_bad} unreadable) -> {p}")


@app.command()
def qc(config: str = ConfigOpt, overrides: list[str] = OverOpt, force: bool = ForceOpt):
    """Tissue/cellularity mask + focus scores per slide."""
    from cytocluster.io.slides import open_slide
    from cytocluster.qc.tissue import run_slide_qc

    cfg, _ = _setup("qc", config, overrides)
    d = outputs_dir(cfg, "qc")
    for r in _slides(cfg).itertuples():
        if _done(d / f"{r.slide_uid}.parquet", force):
            continue
        s = open_slide(r.path)
        tiles, summ = run_slide_qc(s, cfg)
        s.close()
        atomic_write_text(json.dumps(summ), d / f"{r.slide_uid}.json")
        atomic_write_parquet(tiles, d / f"{r.slide_uid}.parquet")
        log.info("%s %s", r.slide_uid, summ)


@app.command()
def detect(config: str = ConfigOpt, overrides: list[str] = OverOpt, force: bool = ForceOpt,
           max_tiles: int = typer.Option(None, help="dev: random sample of N foreground tiles per slide")):
    """Cell detection/segmentation (backend from detect.backend) -> polygons in level-0 pixels."""
    from cytocluster.detect.backends import build_backends
    from cytocluster.detect.run import detect_slide
    from cytocluster.io.slides import open_slide

    cfg, _ = _setup("detect", config, overrides)
    d = outputs_dir(cfg, "detect")
    backends = None
    for r in _slides(cfg).itertuples():
        if _done(d / f"{r.slide_uid}.parquet", force):
            continue
        backends = backends or build_backends(cfg, get_device(cfg.run.device))
        s = open_slide(r.path)
        cells = detect_slide(s, r.slide_uid, backends, cfg, max_tiles=max_tiles)
        s.close()
        atomic_write_parquet(cells, d / f"{r.slide_uid}.parquet")
        log.info("%s: %d cells", r.slide_uid, len(cells))


@app.command("detect-eval")
def detect_eval(config: str = ConfigOpt, overrides: list[str] = OverOpt,
                backends: list[str] = typer.Option(["yolo", "cellpose", "ensemble"], "--backend"),
                include_regex: str = typer.Option(
                    "(?i)^squamous$",
                    help="GT labels to score against. Annotations may hold 3 polygons per cell: squamous (whole cell), "
                         "C (cytoplasm), N (nucleus); detections are whole cells"),
                max_slides: int = 20):
    """Compare detection backends against the GT polygons without detecting whole slides."""
    from omegaconf import OmegaConf

    from cytocluster.detect.backends import build_backends
    from cytocluster.detect.evaluate import evaluate_slide, gt_tiles, render_overlay
    from cytocluster.detect.run import detect_slide
    from cytocluster.io.labels import attach_slide_uids, load_label_dirs
    from cytocluster.io.slides import open_slide

    cfg, out = _setup("detect-eval", config, overrides)
    man = _manifest(cfg)
    gt = load_label_dirs(list(cfg.paths.gt_mask_geojson_dirs), "gt")
    if gt.empty:
        raise typer.BadParameter("no GT geojson found")
    typer.echo("GT label counts:\n" + gt.label_raw.value_counts().head(30).to_string())
    gt = attach_slide_uids(gt[~gt.is_region], man).dropna(subset=["slide_uid"])
    if gt.empty:
        raise typer.BadParameter("GT geojson names did not match any slide in the manifest")
    typer.echo(f"GT on {gt.slide_uid.nunique()} slides")
    if include_regex:
        gt = gt[gt.label_raw.str.contains(include_regex, regex=True)]
    paths = dict(zip(man.slide_uid, man.path))
    mpps = dict(zip(man.slide_uid, man.get("mpp", pd.Series([0.25] * len(man)))))
    rows = []
    d = outputs_dir(cfg, "detect_eval")
    (d / "overlays").mkdir(exist_ok=True)
    for be_name in backends:
        c2 = OmegaConf.merge(cfg, {"detect": {"backend": be_name}})
        try:
            bes = build_backends(c2, get_device(cfg.run.device))
        except Exception as e:
            log.warning("backend %s unavailable: %s", be_name, e)
            continue
        for uid, g in list(gt.groupby("slide_uid"))[:max_slides]:
            s = open_slide(paths[uid])
            f = c2.detect.target_mpp / (mpps.get(uid) or s.mpp)
            tiles = gt_tiles(g, (c2.detect.tile_px - c2.detect.overlap_px) * f)
            pred = detect_slide(s, uid, bes, c2, tiles=tiles)
            if len(pred):
                pred.to_parquet(d / f"pred_{be_name}_{uid}.parquet")
            render_overlay(s, pred, g, d / "overlays" / f"{uid}_{be_name}.png")
            s.close()
            rows.append({"backend": be_name, "slide_uid": uid, **evaluate_slide(pred, g)})
            log.info("%s %s %s", be_name, uid, rows[-1])
    res = pd.DataFrame(rows)
    if res.empty:
        raise typer.BadParameter("no detector backend produced results")
    res.to_csv(d / "per_slide.csv", index=False)
    summ = res.groupby("backend").mean(numeric_only=True)
    summ.to_csv(d / "summary.csv")
    typer.echo(summ.to_string())


@app.command()
def crops(config: str = ConfigOpt, overrides: list[str] = OverOpt, force: bool = ForceOpt):
    """Write cell-centred crops (fixed physical FOV) + masks into tar shards with a byte-offset index."""
    from cytocluster.io.slides import open_slide
    from cytocluster.store.crops import cap_small_cells, write_slide_crops

    cfg, _ = _setup("crops", config, overrides)
    d = outputs_dir(cfg, "crops")
    det = outputs_dir(cfg, "detect")
    keep = ["cell_id", "slide_uid", "cx", "cy", "area_um2", "score", "det_class", "backend", "is_group", "is_small"]
    for r in _slides(cfg, require="detect").itertuples():
        if _done(d / f"{r.slide_uid}.index.parquet", force):
            continue
        cells = pd.read_parquet(det / f"{r.slide_uid}.parquet")
        if cells.empty:
            continue
        cells = cap_small_cells(cells, cfg.crops.get("max_small_per_slide"), seed=f"{cfg.run.seed}-{r.slide_uid}")
        s = open_slide(r.path)
        idx = write_slide_crops(s, cells, d / r.slide_uid, cfg, prefix=r.slide_uid)
        s.close()
        idx = idx.merge(cells[[c for c in keep if c in cells]], on="cell_id", how="left")
        atomic_write_parquet(idx, d / f"{r.slide_uid}.index.parquet")
        log.info("%s: %d crops", r.slide_uid, len(idx))


@app.command()
def morph(config: str = ConfigOpt, overrides: list[str] = OverOpt, force: bool = ForceOpt):
    """Interpretable morphometrics per cell (areas, N/C ratio, hyperchromasia, texture...)."""
    from cytocluster.morph.features import features_parallel

    cfg, _ = _setup("morph", config, overrides)
    d = outputs_dir(cfg, "morph")
    for r in _slides(cfg, require="crops").itertuples():
        if _done(d / f"{r.slide_uid}.parquet", force):
            continue
        idx = pd.read_parquet(outputs_dir(cfg, "crops") / f"{r.slide_uid}.index.parquet")
        f = features_parallel(idx, float(idx.crop_mpp.iloc[0]))
        atomic_write_parquet(f, d / f"{r.slide_uid}.parquet")
        typer.echo(f"{r.slide_uid}: {len(f)} cells")


@app.command()
def labels(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Harmonise the pathologist geojson labels and match them to detected cells (weak proxy labels for evaluation)."""
    import yaml

    from cytocluster.io.labels import attach_slide_uids, harmonise, load_label_dirs, match_labels_to_cells

    cfg, _ = _setup("labels", config, overrides)
    man = _manifest(cfg)
    lab = load_label_dirs(list(cfg.paths.geojson_dirs), "geojson")
    lab = attach_slide_uids(lab[~lab.is_region], man).dropna(subset=["slide_uid"])
    lab["label"] = harmonise(lab, yaml.safe_load(open(_taxonomy_path(cfg))), "geojson")
    d = outputs_dir(cfg, "labels")
    atomic_write_parquet(lab, d / "geojson_labels.parquet")
    det = outputs_dir(cfg, "detect")
    files = [det / f"{u}.parquet" for u in lab.slide_uid.unique() if (det / f"{u}.parquet").exists()]
    if files:
        cells = read_parquets(files, columns=["cell_id", "slide_uid", "cx", "cy", "wkt"])
        m = match_labels_to_cells(lab, cells).dropna(subset=["cell_id"])
        proxy = m.groupby("cell_id").agg(label=("label", "first"), label_raw=("label_raw", "first"),
                                         n_ann=("ann_id", "size")).reset_index()
        atomic_write_parquet(proxy, d / "proxy.parquet")
        typer.echo(f"{len(lab)} labels, {len(proxy)} matched cells\n{proxy.label_raw.value_counts().to_string()}")
    else:
        typer.echo(f"{len(lab)} labels (no detections yet on labelled slides)")


def _label_sets(cfg, names: list[str]) -> dict[str, pd.DataFrame]:
    """Labelled crop sets shared by bench and atypia: ``geojson`` (crops centred on the polygon annotations,
    built once under bench/sets) and public datasets (sampled ``bench.public_per_class`` per class)."""
    from cytocluster.eval.bench import build_label_crops, sample_public
    from cytocluster.io.public import index_public

    sd = outputs_dir(cfg, "bench", "sets")
    sets: dict[str, pd.DataFrame] = {}
    if "geojson" in names:
        p = sd / "geojson.parquet"
        if not p.exists():
            lab = pd.read_parquet(outputs_dir(cfg, "labels") / "geojson_labels.parquet")
            lab = lab.dropna(subset=["label"]) if lab.label.notna().any() else lab.assign(label=lab.label_raw)
            crops_ = build_label_crops(lab, _manifest(cfg), str(outputs_dir(cfg, "bench", "label_crops")), cfg)
            atomic_write_parquet(crops_.assign(group=crops_.slide_uid), p)
        sets["geojson"] = pd.read_parquet(p)
    public = [s for s in names if s != "geojson"]
    if public:
        p = sd / "public_index.parquet"
        if not p.exists():
            atomic_write_parquet(index_public(cfg.paths.public_pngs), p)
        pub = sample_public(pd.read_parquet(p), int(cfg.bench.public_per_class), public, cfg.run.seed)
        for src, g in pub.groupby("source"):
            g = g.assign(label=g.label_raw).reset_index(drop=True)
            atomic_write_parquet(g, sd / f"{src}.parquet")
            sets[src] = g
    return sets


# ----------------------------------------------------------------------------- stage 1: encoder benchmark
@app.command()
def bench(config: str = ConfigOpt, overrides: list[str] = OverOpt,
          encoders: list[str] = typer.Option(None, "--encoder", help="default: encoders.benchmark"),
          n_unlabelled: int = 20000):
    """Benchmark frozen encoders x FOV x pooling on in-domain labels + public sets (kNN, linear, clustering, leakage)."""
    from cytocluster.eval.bench import run_bench

    cfg, out = _setup("bench", config, overrides)
    d = outputs_dir(cfg, "bench")
    sets = _label_sets(cfg, list(cfg.bench.label_sets))
    unl = None
    ci = _crop_index(cfg)
    if len(ci):
        from cytocluster.cluster.hier import stratified_subsample

        unl = ci.iloc[stratified_subsample(ci, n_unlabelled, seed=cfg.run.seed)].reset_index(drop=True)
    for k, v in sets.items():
        log.info("set %s: %d cells, %d classes", k, len(v), v.label.nunique())
    res = run_bench(cfg, sets, list(encoders or cfg.encoders.benchmark), get_device(cfg.run.device), str(d), unl)
    typer.echo(pd.read_csv(d / "bench_ranking.csv").head(15).to_string() if (d / "bench_ranking.csv").stat().st_size > 1
               else res.to_string())


# ----------------------------------------------------------------------------- stage 2: embeddings
@app.command()
def embed(config: str = ConfigOpt, overrides: list[str] = OverOpt, force: bool = ForceOpt):
    """Embed every crop with embed.encoder (+ embed.checkpoint for the SSL-adapted model)."""
    from cytocluster.embed.extract import CropDataset, embed_dataset, embed_resumable, save_embeddings
    from cytocluster.encoders.registry import build_encoder

    cfg, _ = _setup("embed", config, overrides)
    name = _embed_name(cfg)
    d = outputs_dir(cfg, "embed", name)
    dev = get_device(cfg.run.device)
    model = info = None
    for r in _slides(cfg, require="crops").itertuples():
        if _done(d / f"{r.slide_uid}.npy", force):
            continue
        if model is None:
            model, info = build_encoder(cfg.embed.encoder, cfg, cfg.embed.checkpoint)
        idx = pd.read_parquet(outputs_dir(cfg, "crops") / f"{r.slide_uid}.index.parquet")

        def _run(part, _idx=idx, _model=model, _info=info):
            ds = CropDataset(_idx.iloc[part].reset_index(drop=True), _info, cfg.embed.fov_um)
            return embed_dataset(_model, ds, [cfg.embed.pooling], dev, cfg.embed.batch_size, cfg.run.num_workers,
                                 "none", cfg.embed.fp16)[cfg.embed.pooling]

        X = embed_resumable(_run, len(idx), d / f"{r.slide_uid}.part", int(cfg.embed.chunk_cells))
        save_embeddings(str(d / r.slide_uid), idx.cell_id.tolist(), X,
                        {"encoder": cfg.embed.encoder, "checkpoint": cfg.embed.checkpoint, "fov_um": cfg.embed.fov_um,
                         "pooling": cfg.embed.pooling})
        shutil.rmtree(d / f"{r.slide_uid}.part", ignore_errors=True)
        log.info("%s: %s", r.slide_uid, X.shape)


@app.command()
def curate(config: str = ConfigOpt, overrides: list[str] = OverOpt,
           source: str = typer.Option(None, help="embedding name used for curation (default: embed.encoder)")):
    """Balanced hierarchical-k-means selection of cells for SSL (DINOv2-style data curation)."""
    from cytocluster.cluster.hier import stratified_subsample
    from cytocluster.ssl.curate import curate as _curate
    from cytocluster.utils.common import l2norm

    cfg, _ = _setup("curate", config, overrides)
    emb = _load_slide_embeddings(cfg, source or cfg.embed.encoder)
    pool = stratified_subsample(emb.cells, int(min(cfg.ssl.curate_pool, len(emb))), seed=cfg.run.seed)
    keep = _curate(l2norm(emb.take(pool)), int(min(cfg.ssl.curated_size, len(pool))), cfg.run.seed)
    sel = emb.cells.iloc[pool[keep]]
    idx = _crop_index(cfg).merge(sel[["cell_id"]], on="cell_id")
    p = atomic_write_parquet(idx, outputs_dir(cfg, "ssl") / "curated_index.parquet")
    typer.echo(f"curated {len(idx)} / {len(emb)} cells from {idx.slide_uid.nunique()} slides -> {p}")


@app.command()
def ssl(config: str = ConfigOpt, overrides: list[str] = OverOpt, max_steps: int = None,
        holdout_frac: float = typer.Option(0.1, help="fraction of slides held out from SSL")):
    """Continued DINO+iBOT pretraining of CytoFM on curated cells (launch with torchrun for multi-GPU)."""
    from cytocluster.ssl.train import train

    cfg, _ = _setup("ssl", config, overrides)
    d = outputs_dir(cfg, "ssl")
    idx = pd.read_parquet(d / "curated_index.parquet")
    ev_p = outputs_dir(cfg, "bench", "sets") / "geojson.parquet"
    ev = pd.read_parquet(ev_p) if ev_p.exists() else None
    # never train on slides used for evaluation, plus a random holdout of slides
    held = set(ev.slide_uid) if ev is not None else set()
    rng = np.random.default_rng(cfg.run.seed)
    other = sorted(set(idx.slide_uid) - held)
    held |= set(rng.choice(other, int(len(other) * holdout_frac), replace=False)) if other else set()
    atomic_write_text("\n".join(sorted(held)), d / "heldout_slides.txt")
    tr = idx[~idx.slide_uid.isin(held)].reset_index(drop=True)
    log.info("SSL train cells %d (%d slides); %d slides held out", len(tr), tr.slide_uid.nunique(), len(held))
    r = train(cfg, tr, str(d / "run"), ev, max_steps)
    typer.echo(json.dumps(r))


# ----------------------------------------------------------------------------- stage 3: batch, cluster, rare
@app.command()
def batch(config: str = ConfigOpt, overrides: list[str] = OverOpt, fit_n: int = 300_000):
    """PCA + batch correction (none/center/harmony; ``auto`` picks min slide leakage w/o losing label signal)."""
    from cytocluster.batch.correct import BatchModel, choose_method, fit_batch_model
    from cytocluster.cluster.hier import stratified_subsample

    cfg, _ = _setup("batch", config, overrides)
    name = _embed_name(cfg)
    emb = _load_slide_embeddings(cfg, name)
    # SlideEmbeddings keeps whatever is on disk: refuse to silently drop a slide whose embed task failed
    missing = sorted(set(_slides(cfg, require="crops").slide_uid) - set(emb.uids))
    if missing:
        raise typer.BadParameter(f"{len(missing)} slide(s) not embedded under {name}: {missing[:10]} "
                                 "(re-run embed, or restrict with -o slides.include=[...])")
    cells = emb.cells.copy()
    man = _manifest(cfg)
    key = cfg.batch.key if cfg.batch.key in man else "slide_uid"
    cells["batch"] = cells.slide_uid.map(dict(zip(man.slide_uid, man[key].astype(str))))
    prox_p = outputs_dir(cfg, "labels") / "proxy.parquet"
    if prox_p.exists():
        cells = cells.merge(pd.read_parquet(prox_p)[["cell_id", "label"]], on="cell_id", how="left")
    sub = stratified_subsample(cells, min(fit_n, len(cells)), seed=cfg.run.seed)
    # always keep labelled cells in the fitting subsample so `auto` can check label preservation
    if "label" in cells:
        sub = np.union1d(sub, np.flatnonzero(cells.label.notna().to_numpy()))
    b = cells.batch.to_numpy()
    X_sub = emb.take(sub)
    method = cfg.batch.method
    d = outputs_dir(cfg, "batch", name)
    if method == "auto":
        labs = cells.label.to_numpy()[sub] if "label" in cells else None
        method, rows = choose_method(X_sub, b[sub], labs, int(cfg.batch.pca_dim), cfg.run.seed)
        pd.DataFrame(rows).to_csv(d / "method_selection.csv", index=False)
    bm: BatchModel = fit_batch_model(X_sub, b[sub], method, int(cfg.batch.pca_dim), cfg.run.seed)
    bm.save(d / "model.pkl")
    del X_sub
    Z = None  # written slide by slide into a .npy memmap: cohort-scale embeddings never sit in memory at once
    tmp = d / "Z.tmp.npy"
    for start, X in emb:
        z = bm.transform(X, b[start: start + len(X)]).astype(np.float32)
        if Z is None:
            Z = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(emb), z.shape[1]))
        Z[start: start + len(z)] = z
    Z.flush()
    os.replace(tmp, d / "Z.npy")
    atomic_write_parquet(cells.drop(columns=["label"], errors="ignore"), d / "cells.parquet")
    typer.echo(f"batch method={method}; Z {Z.shape} -> {d}")


@app.command()
def cluster(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Two-level clustering (L1 Leiden/k-means + per-L1 stability-selected L2) on a stratified subsample,
    then kNN assignment of all cells."""
    from cytocluster.cluster.hier import assign_all, fit_hierarchy, stratified_subsample

    cfg, _ = _setup("cluster", config, overrides)
    cells, Z = _batch_outputs(cfg)  # memmap: only the subsample is loaded; the rest is assigned in chunks
    from cytocluster.utils.common import l2norm

    c = cfg.cluster
    comp = _compartments(cfg, cells)
    budget = int(c.subsample)
    lab = pd.DataFrame({"l1": "", "l2": "", "assign_conf": 1.0}, index=range(len(cells)))
    in_sub = np.zeros(len(cells), bool)
    stabs, sweeps = [], []
    for pre in sorted(set(comp)):
        ii = np.flatnonzero(comp == pre)
        share = 1.0 if len(set(comp)) == 1 else float(c.small_frac if pre == "S" else 1 - c.small_frac)
        n_sub = min(len(ii), int(round(budget * share)))
        sub = ii[stratified_subsample(cells.iloc[ii], n_sub, c.stratify_by, c.get("max_per_slide"), cfg.run.seed)]
        log.info("compartment %s: %d cells, clustering a slide-balanced subsample of %d", pre, len(ii), len(sub))
        order = np.argsort(sub)
        Zs = np.empty((len(sub), Z.shape[1]), np.float32)
        Zs[order] = Z[sub[order]]
        Zs = l2norm(Zs)
        ref, stab, sweep = fit_hierarchy(Zs, cfg, prefix=pre)
        stabs.append(stab.assign(compartment=pre))
        sweeps.append(sweep.assign(compartment=pre))
        if len(sub) < len(ii):
            a = assign_all(Zs, ref, Z, int(c.knn), rows=ii)
            lab.loc[ii, ["l1", "l2", "assign_conf"]] = a[["l1", "l2", "assign_conf"]].to_numpy()
        lab.loc[sub, ["l1", "l2"]] = ref[["l1", "l2"]].to_numpy()
        lab.loc[sub, "assign_conf"] = 1.0
        in_sub[sub] = True
    lab["assign_conf"] = lab.assign_conf.astype(float)
    d = outputs_dir(cfg, "cluster")
    atomic_write_parquet(pd.concat(stabs, ignore_index=True), d / "stability.parquet")
    atomic_write_parquet(pd.concat(sweeps, ignore_index=True), d / "sweep.parquet")
    out = pd.concat([cells[["cell_id", "slide_uid"]].reset_index(drop=True), lab], axis=1)
    out["compartment"] = comp
    out["in_subsample"] = in_sub
    atomic_write_parquet(out, d / "cells.parquet")
    typer.echo(f"L1={out.l1.nunique()} L2={out.l2.nunique()} clusters over {len(out)} cells -> {d}")


def _compartments(cfg, cells: pd.DataFrame) -> np.ndarray:
    """Per-cell compartment: ``E`` cell-sized objects (mostly epithelial) and ``S`` small objects (detect.is_small:
    RBCs, leukocytes, bare nuclei, debris), clustered separately so small objects (often the majority of
    detections) cannot absorb epithelial phenotypes. ``C`` (single compartment) when disabled or too few cells."""
    c = cfg.cluster
    one = np.full(len(cells), "C", dtype=object)
    if not c.get("compartments", False):
        return one
    ci = _crop_index(cfg, cells.slide_uid.unique())
    if "is_small" not in ci:
        log.warning("crop index has no is_small column; clustering a single compartment")
        return one
    small = cells[["cell_id"]].merge(ci[["cell_id", "is_small"]].drop_duplicates("cell_id"), on="cell_id", how="left")
    small = small.is_small.fillna(False).to_numpy(bool)
    if min(small.sum(), (~small).sum()) < int(c.get("compartment_min_cells", 2000)):
        return one
    return np.where(small, "S", "E").astype(object)


def _aligned_morph(cfg, cell_ids: pd.Series) -> pd.DataFrame | None:
    files = sorted(outputs_dir(cfg, "morph").glob("*.parquet"))
    if not files:
        return None
    m = read_parquets(files).drop_duplicates("cell_id").set_index("cell_id")
    return m.reindex(cell_ids.values).reset_index(drop=True)


@app.command()
def rare(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Context-aware rare-cell scores (within-L1 kNN distance, LOF, iForest, morphometric z + global kNN)."""
    from cytocluster.rare.score import rare_scores

    cfg, _ = _setup("rare", config, overrides)
    cells, Z = _batch_outputs(cfg)
    cl = pd.read_parquet(outputs_dir(cfg, "cluster") / "cells.parquet")
    assert (cl.cell_id.values == cells.cell_id.values).all(), "cluster/batch outputs out of sync"
    morph_ = _aligned_morph(cfg, cells.cell_id)
    r = rare_scores(load_l2norm(Z), cl.l1.to_numpy(), morph_, cfg)
    r.insert(0, "cell_id", cells.cell_id.values)
    atomic_write_parquet(r, outputs_dir(cfg, "rare") / "rare.parquet")
    typer.echo(f"{int(r.rare_candidate.sum())} rare candidates")


@app.command()
def atypia(config: str = ConfigOpt, overrides: list[str] = OverOpt, force: bool = ForceOpt):
    """Weakly supervised atypia score for every cell: a linear probe on the frozen pipeline embeddings, trained on
    the existing annotations (+ optional public sets) with a random-cell background class, validated
    leave-one-slide-out (within-slide AUROC)."""
    import joblib

    from cytocluster.cluster.hier import stratified_subsample
    from cytocluster.embed.extract import CropDataset, embed_dataset
    from cytocluster.encoders.registry import build_encoder
    from cytocluster.rare.atypia import GEOJSON_MAP, PUBLIC_MAP, fit_atypia, score_cells
    from cytocluster.utils.common import l2norm

    cfg, _ = _setup("atypia", config, overrides)
    a = cfg.atypia
    name = _embed_name(cfg)
    d = outputs_dir(cfg, "atypia")
    sets = _label_sets(cfg, ["geojson", *a.public])

    def part_settings(part: str) -> dict:
        """Encoder settings of an embedding folder (from the embed step's metadata; current config as fallback)."""
        metas = sorted(outputs_dir(cfg, "embed", part).glob("*.json"))
        m = json.loads(metas[0].read_text()) if metas else {}
        return {"encoder": m.get("encoder", cfg.embed.encoder), "checkpoint": m.get("checkpoint", cfg.embed.checkpoint),
                "fov_um": m.get("fov_um", cfg.embed.fov_um), "pooling": m.get("pooling", cfg.embed.pooling)}

    parts = {p: part_settings(p) for p in name.split("+")}

    def emb(set_name: str, df: pd.DataFrame, native: bool) -> np.ndarray:
        """Label-set features built exactly like the slide embeddings: per-part L2-normalised, concatenated."""
        out = []
        for part, ps in parts.items():
            p = d / f"{part}__{set_name}.npy"
            if p.exists() and not force and len(np.load(p, mmap_mode="r")) == len(df):
                X = np.load(p)
            else:
                model, info = build_encoder(ps["encoder"], cfg, ps["checkpoint"])
                X = embed_dataset(model, CropDataset(df.reset_index(drop=True), info, None if native else ps["fov_um"]),
                                  [ps["pooling"]], get_device(cfg.run.device), cfg.embed.batch_size,
                                  cfg.run.num_workers, "none", cfg.embed.fp16)[ps["pooling"]]
                np.save(p, X.astype(np.float32))
                del model
            out.append(l2norm(np.asarray(X, dtype=np.float32)))
        return l2norm(np.concatenate(out, axis=1))

    lab = sets["geojson"]
    lab = lab[lab.label.isin(GEOJSON_MAP)].reset_index(drop=True)
    X_lab = emb("geojson", lab, native=False)
    y_lab = lab.label.map(GEOJSON_MAP).to_numpy(object)
    X_pub, y_pub = [], []
    for s in a.public:
        df = sets[s].assign(y=lambda t, s=s: t.label.map(PUBLIC_MAP[s])).dropna(subset=["y"]).reset_index(drop=True)
        X_pub.append(emb(s, df, native=True))
        y_pub.append(df.y.to_numpy(object))
    emb = _load_slide_embeddings(cfg, name)
    cells = emb.cells
    pp = outputs_dir(cfg, "labels") / "proxy.parquet"
    labelled = set(pd.read_parquet(pp).cell_id) if pp.exists() else set()
    pool = np.flatnonzero(~cells.cell_id.isin(labelled).to_numpy())
    bg = pool[stratified_subsample(cells.iloc[pool], int(a.n_background), seed=cfg.run.seed)]
    model, res, oof = fit_atypia(X_lab, y_lab, lab.group.astype(str).to_numpy(), l2norm(emb.take(bg)),
                                 np.vstack(X_pub) if X_pub else None, np.concatenate(y_pub) if y_pub else None,
                                 tuple(a.C_grid), float(a.get("gate_keep", 0.95)))
    res.to_csv(d / "loso.csv", index=False)
    atomic_write_parquet(lab[["cell_id", "slide_uid", "label"]].assign(oof_atypia=oof), d / "loso_oof.parquet")
    joblib.dump(model, d / "probe.joblib")
    sc = pd.concat([score_cells(model, l2norm(X)) for _, X in emb], ignore_index=True)
    sc.insert(0, "cell_id", cells.cell_id.values)
    atomic_write_parquet(sc, d / "atypia.parquet")
    sel = res[res.selected].iloc[0]
    typer.echo(res.round(3).to_string())
    typer.echo(f"selected {sel.train} C={sel.C}: within-slide AUROC {sel.auc_within:.3f} ({sel.n_slides} slides), "
               f"gate threshold {model.gate_thr}; "
               f"scored {len(sc)} cells -> {d}")


@app.command()
def name(config: str = ConfigOpt, overrides: list[str] = OverOpt, per_cluster: int = 200):
    """CONCH zero-shot suggestions for each cluster (shown to the reviewer; never used as ground truth)."""
    import torch
    from torch.utils.data import DataLoader

    from cytocluster.embed.extract import CropDataset
    from cytocluster.encoders.registry import build_encoder
    from cytocluster.naming.zeroshot import (
        image_embeddings,
        load_prompts,
        name_clusters,
        text_embeddings,
        validate_zeroshot,
    )

    cfg, _ = _setup("name", config, overrides)
    dev = get_device(cfg.run.device)
    cl = pd.read_parquet(outputs_dir(cfg, "cluster") / "cells.parquet")
    sample = cl.sample(frac=1.0, random_state=0).groupby("l2", sort=False).head(per_cluster)
    idx = _crop_index(cfg, sample.slide_uid.unique()).merge(sample[["cell_id", "l1", "l2"]], on="cell_id")
    wrapper, info = build_encoder("conch", cfg)
    clip = wrapper.model.to(dev).eval()
    names_, T = text_embeddings(clip, load_prompts(_taxonomy_path(cfg)), dev)
    T = T.float().cpu().numpy()

    def _embed(ix):
        embs = []
        dl = DataLoader(CropDataset(ix, info, cfg.embed.fov_um), batch_size=128, num_workers=cfg.run.num_workers)
        with torch.no_grad():
            for x, _ in dl:
                embs.append(image_embeddings(clip, x, dev).float().cpu().numpy())
        return np.concatenate(embs)

    E = _embed(idx)
    out = pd.concat([name_clusters(E, idx.l1.to_numpy(), names_, T), name_clusters(E, idx.l2.to_numpy(), names_, T)])
    val: dict = {"status": "unvalidated", "min_auroc": float(cfg.naming.min_auroc)}
    pp = outputs_dir(cfg, "labels") / "proxy.parquet"
    if pp.exists():
        pr = pd.read_parquet(pp, columns=["cell_id", "label"])
        pr = pr.sample(n=min(len(pr), int(cfg.naming.max_validation_cells)), random_state=0)
        pix = _crop_index(cfg).merge(pr, on="cell_id")
        if len(pix):
            val.update(validate_zeroshot(_embed(pix), pix.label, names_, T, E))
            auc = val.get("auroc_abnormal_debiased")
            if auc is not None:
                val["status"] = "validated" if auc >= val["min_auroc"] else "failed"
    out["name_status"] = val["status"]
    d = outputs_dir(cfg, "naming")
    atomic_write_parquet(out, d / "names.parquet")
    (d / "validation.json").write_text(json.dumps(val, indent=2))
    typer.echo(out.head(20).to_string())
    typer.echo(f"zero-shot validation: {json.dumps(val)}")
    if val["status"] == "failed":
        typer.echo("CONCH suggestions do not separate abnormal from benign proxy-labelled cells; review-build will omit them")


# ----------------------------------------------------------------------------- stage 4: review + propagation
def _review_cells(cfg) -> tuple[pd.DataFrame, np.ndarray]:
    cells, Z = _batch_outputs(cfg)
    cl = pd.read_parquet(outputs_dir(cfg, "cluster") / "cells.parquet")
    df = cl.copy()
    ci = _crop_index(cfg)
    df = df.merge(ci.drop(columns=["slide_uid"], errors="ignore"), on="cell_id", how="left")
    m = _aligned_morph(cfg, df.cell_id)
    if m is not None:
        df = pd.concat([df, m.drop(columns=["cell_id"], errors="ignore")], axis=1)
    rp = outputs_dir(cfg, "rare") / "rare.parquet"
    if rp.exists():
        df = df.merge(pd.read_parquet(rp)[["cell_id", "rare_score", "rare_candidate"]], on="cell_id", how="left")
    ap = outputs_dir(cfg, "atypia") / "atypia.parquet"
    if ap.exists():
        df = df.merge(pd.read_parquet(ap, columns=["cell_id", "atypia_score"]), on="cell_id", how="left")
    pp = outputs_dir(cfg, "labels") / "proxy.parquet"
    if pp.exists():
        df = df.merge(pd.read_parquet(pp)[["cell_id", "label"]], on="cell_id", how="left")
    man = _manifest(cfg)
    if "slide_status" in man:
        df["slide_status"] = df.slide_uid.map(dict(zip(man.slide_uid, man.slide_status))).fillna("unknown")
    if "mpp" in man and "mpp" not in df:  # level-0 um/px: candidate de-duplication works in um
        df["mpp"] = df.slide_uid.map(dict(zip(man.slide_uid, man.mpp)))
    assert (df.cell_id.values == cells.cell_id.values).all()
    return df, load_l2norm(Z)


@app.command("review-build")
def review_build(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Assemble the review bundle: report cards, exemplars, purity pools, merge tree, rare list."""
    from cytocluster.review.build import build_bundle

    cfg, _ = _setup("review-build", config, overrides)
    df, Z = _review_cells(cfg)
    stab = pd.read_parquet(outputs_dir(cfg, "cluster") / "stability.parquet")
    np_ = outputs_dir(cfg, "naming") / "names.parquet"
    names_ = pd.read_parquet(np_) if np_.exists() else None
    if names_ is not None and "name_status" in names_ and (names_.name_status == "failed").all():
        log.warning("CONCH names failed validation against proxy labels (naming/validation.json); not shown")
        names_ = None
    p = build_bundle(df, Z, outputs_dir(cfg, "review", "bundle"), cfg, stab, names_)
    typer.echo(f"bundle -> {p}")


def _propagate_launcher(cfg, config, overrides) -> dict:
    """How the review app runs ``propagate`` with this server's config/DB: a SLURM job when sbatch is available,
    otherwise a child process."""
    import sys

    args = ["propagate", *(["-c", str(Path(config).resolve())] if config else [])]
    for o in overrides or []:
        args += ["-o", o]
    local = [sys.executable, "-m", "cytocluster", *args]
    project = Path(os.environ.get("PROJECT") or Path(__file__).resolve().parents[2])
    step, job = project / "slurm" / "step.sbatch", cfg.propagate.get("job") or {}
    d = propagate_dir(cfg)
    submit = None
    if shutil.which("sbatch") and step.exists():
        acct = os.environ.get("SLURM_JOB_ACCOUNT") or os.environ.get("SBATCH_ACCOUNT")
        submit = ["sbatch", "--parsable", *([f"--account={acct}"] if acct else []),
                  f"--cpus-per-task={job.get('cpus', 8)}",
                  f"--mem={job.get('mem', '64G')}", f"--time={job.get('time', '2:00:00')}", "--job-name=cc_propagate",
                  f"--output={d}/job_%j.out", str(step), *args]
    return {"dir": str(d), "submit": submit, "local": local}


@app.command("review-serve")
def review_serve(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Serve the review app on review.host:review.port (localhost; tunnel with ssh -L 8765:localhost:8765)."""
    import uvicorn

    from cytocluster.review.app import create_app

    cfg, _ = _setup("review-serve", config, overrides)
    r = cfg.review
    a = create_app(str(outputs_dir(cfg, "review", "bundle")), review_db(cfg), _taxonomy_path(cfg), r.purity_accept_lower,
                   r.purity_reject_upper, int(r.purity_sample), dict(cfg.get("active", None) or {}),
                   str(outputs_dir(cfg, "crops")), str(outputs_dir(cfg, "manifest") / "manifest.parquet"),
                   _propagate_launcher(cfg, config, overrides), detect_dir=str(outputs_dir(cfg, "detect")),
                   mask_dilate_um=float(r.get("mask_dilate_um", 1.0)))
    typer.echo(f"open http://{r.host}:{r.port}")
    uvicorn.run(a, host=r.host, port=int(r.port), log_level="warning")


@app.command("review-slides")
def review_slides(config: str = ConfigOpt, overrides: list[str] = OverOpt,
                  workers: int = typer.Option(8, help="slides processed in parallel"),
                  thumb_px: int = typer.Option(1600, help="thumbnail long side (px)")):
    """Per-slide tables + thumbnails for slide-by-slide review (adds to the existing review bundle)."""
    from cytocluster.review.slides import build_slides

    cfg, _ = _setup("review-slides", config, overrides)
    cl = pd.read_parquet(outputs_dir(cfg, "cluster") / "cells.parquet", columns=["cell_id", "slide_uid", "l1", "l2"])
    for stage, f, col in (("rare", "rare.parquet", "rare_score"), ("atypia", "atypia.parquet", "atypia_score")):
        p = outputs_dir(cfg, stage) / f
        if not p.exists():
            continue
        x = pd.read_parquet(p, columns=["cell_id", col])
        if len(x) == len(cl) and (x.cell_id.values == cl.cell_id.values).all():
            cl[col] = x[col].to_numpy()
        else:
            cl = cl.merge(x, on="cell_id", how="left")
        del x
    out = build_slides(cl, _manifest(cfg), outputs_dir(cfg, "crops"), outputs_dir(cfg, "review", "bundle"),
                       thumb_px, workers)
    typer.echo(f"{len(out)} slides -> {outputs_dir(cfg, 'review', 'bundle')}")


@app.command("review-map")
def review_map(config: str = ConfigOpt, overrides: list[str] = OverOpt,
               jobs: int = typer.Option(-1, help="UMAP threads (-1 = all)"),
               only_3d: bool = typer.Option(False, "--only-3d", help="add the 3-D layout to the existing map only")):
    """UMAP of the clustering for the review app's Map tab (adds map.parquet to the existing review bundle);
    2-D and 3-D layouts of the same cells."""
    from cytocluster.review.cellmap import add_3d, build_map

    cfg, _ = _setup("review-map", config, overrides)
    cells, Z = _batch_outputs(cfg)
    cl = pd.read_parquet(outputs_dir(cfg, "cluster") / "cells.parquet", columns=["cell_id", "slide_uid", "l1", "l2"])
    assert (cl.cell_id.values == cells.cell_id.values).all(), "cluster and batch outputs are not aligned"
    del cells
    opts = dict(cfg.review.get("map", None) or {})
    if only_3d:
        m = add_3d(cl, Z, outputs_dir(cfg, "review", "bundle"), opts, jobs)
        typer.echo(f"map: 3-D layout for {len(m)} points -> {outputs_dir(cfg, 'review', 'bundle')}")
        return
    m = build_map(cl, Z, outputs_dir(cfg, "review", "bundle"), outputs_dir(cfg, "crops"), opts, int(cfg.run.seed), jobs)
    typer.echo(f"map: {len(m)} points -> {outputs_dir(cfg, 'review', 'bundle')}")


@app.command("review-merge")
def review_merge(src: list[str] = typer.Argument(..., help="reviewers' review.sqlite files"),
                 config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Append other reviewers' databases (each from their own review-serve job) to the project review DB;
    safe to repeat."""
    from cytocluster.review.merge import merge_db

    cfg, _ = _setup("review-merge", config, overrides)
    for s in src:
        typer.echo(f"{s}: {merge_db(s, review_db(cfg))}")


@app.command()
def propagate(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Labels for every cell from the review DB: reviewed cells + accepted/junk clusters train a linear classifier
    on the batch embeddings, streamed over all cells; flags likely label errors for re-review."""
    import time

    from cytocluster.propagate.allcells import label_all_cells
    from cytocluster.review.active import ARTIFACT
    from cytocluster.review.app import export_labels, junk_clusters

    cfg, _ = _setup("propagate", config, overrides)
    t0, db, d = time.time(), review_db(cfg), propagate_dir(cfg)
    cells, Z = _batch_outputs(cfg)
    import pyarrow.parquet as pq

    cp = outputs_dir(cfg, "cluster") / "cells.parquet"
    meta = pd.read_parquet(cp, columns=[c for c in ("cell_id", "slide_uid", "l2") if c in pq.read_schema(cp).names])
    if len(meta) != len(cells) or not cells.cell_id.iloc[:: max(1, len(cells) // 10000)].astype(str).equals(
            meta.cell_id.iloc[:: max(1, len(meta) // 10000)].astype(str)):
        raise typer.BadParameter("cluster/cells.parquet is not row-aligned with the batch embeddings")
    del cells
    if "slide_uid" not in meta:
        meta["slide_uid"] = meta.cell_id.astype(str).str.rsplit("_", n=1).str[0]
    cluster_labels, cell_labels = export_labels(db)
    hp = outputs_dir(cfg, "review", "bundle") / "heldout.parquet"
    if hp.exists():   # also when the DB never registered them (e.g. a merge of older reviewer DBs)
        for c in pd.read_parquet(hp, columns=["cell_id"]).cell_id.astype(str):
            cell_labels.pop(c, None)
    for c in junk_clusters(db):
        cluster_labels.setdefault(c, ARTIFACT)
    # accepted L1 labels apply to their L2 children unless the child has its own label
    l2_lab = {c: cluster_labels.get(c, cluster_labels.get(c.split(".")[0])) for c in meta.l2.astype(str).unique()}
    l2_lab = {k: v for k, v in l2_lab.items() if v is not None}
    if not l2_lab and not cell_labels:
        raise typer.BadParameter(f"no accepted cluster labels or cell labels in {db} yet")
    p = cfg.propagate
    out, tables, summary = label_all_cells(
        Z, meta, l2_lab, cell_labels, per_cluster=int(p.per_cluster), cell_weight=float(p.cell_weight), C=float(p.C),
        min_confidence=float(p.min_confidence), suspect_p=float(p.suspect_p), check_per_slide=int(p.check_per_slide),
        chunk=int(p.chunk), seed=int(cfg.run.seed))
    atomic_write_parquet(out, d / "labels.parquet")
    for k, t in tables.items():
        atomic_write_parquet(t, d / f"{k}.parquet")
    status = {"state": "done", "finished": time.time(), "seconds": round(time.time() - t0, 1), "db": db,
              "job": os.environ.get("CC_PROPAGATE_JOB") or os.environ.get("SLURM_JOB_ID"), **summary}
    tmp = d / "status.json.tmp"
    tmp.write_text(json.dumps(status, indent=1))
    tmp.replace(d / "status.json")
    typer.echo(json.dumps({k: status[k] for k in ("n_cells", "labelled_frac", "by_source", "label_counts",
                                                  "cv_reviewed_cells", "n_suspect", "n_label_issues", "seconds")}))


@app.command("heldout-eval")
def heldout_eval(config: str = ConfigOpt, overrides: list[str] = OverOpt):
    """Accuracy of the latest propagated labels on the blind held-out set (review app, Held-out tab). Writes
    heldout_eval.json / _classes.csv / _cells.csv next to the propagated labels."""
    from cytocluster.eval.heldout import evaluate_heldout
    from cytocluster.review.app import Store, heldout_labels

    cfg, _ = _setup("heldout-eval", config, overrides)
    d = propagate_dir(cfg)
    truth = heldout_labels(Store(review_db(cfg)))
    if truth.empty:
        raise typer.BadParameter(f"no held-out labels in {review_db(cfg)} yet")
    if not (d / "labels.parquet").exists():
        raise typer.BadParameter(f"no propagated labels in {d}: run propagate first")
    cols = [c for c in ("cell_id", "label", "confidence") if c in pq_names(d / "labels.parquet")]
    pred = pd.read_parquet(d / "labels.parquet", columns=cols, filters=[("cell_id", "in", list(truth.cell_id.unique()))])
    summary, per_class, cells = evaluate_heldout(truth, pred)
    summary["labels"] = str(d / "labels.parquet")
    atomic_write_text(json.dumps(summary, indent=2), d / "heldout_eval.json")
    per_class.to_csv(d / "heldout_eval_classes.csv", index=False)
    cells.to_csv(d / "heldout_eval_cells.csv", index=False)
    typer.echo(json.dumps(summary, indent=2))
    if len(per_class):
        typer.echo(per_class.to_string(index=False))


def pq_names(path) -> list[str]:
    import pyarrow.parquet as pq

    return pq.read_schema(path).names


@app.command()
def evaluate(config: str = ConfigOpt, overrides: list[str] = OverOpt,
             cluster_dir: str = typer.Option(None, help="evaluate this cluster folder instead (e.g. outputs/pilot/_v0/cluster)"),
             atypia_dir: str = typer.Option(None, help="atypia folder to use (default: this run/variant's)")):
    """Compare clusterings: proxy-label agreement and purity, abnormal-cell concentration, slide leakage and atypia
    enrichment. Writes eval.json + eval_labels.csv next to the evaluated cells.parquet."""
    from cytocluster.eval.clusters import evaluate as run_eval

    cfg, _ = _setup("evaluate", config, overrides)
    d = Path(cluster_dir) if cluster_dir else outputs_dir(cfg, "cluster")
    cl = pd.read_parquet(d / "cells.parquet")
    pp = outputs_dir(cfg, "labels") / "proxy.parquet"
    ap = (Path(atypia_dir) if atypia_dir else outputs_dir(cfg, "atypia")) / "atypia.parquet"
    summary, table = run_eval(cl, pd.read_parquet(pp) if pp.exists() else None,
                              pd.read_parquet(ap, columns=["cell_id", "atypia_score"]) if ap.exists() else None)
    summary.update({"cluster_dir": str(d), "atypia": str(ap) if ap.exists() else None})
    atomic_write_text(json.dumps(summary, indent=2), d / "eval.json")
    if table is not None:
        table.to_csv(d / "eval_labels.csv", index=False)
    typer.echo(json.dumps(summary, indent=2))
    if table is not None:
        typer.echo(table.to_string(index=False))


@app.command()
def simulate(config: str = ConfigOpt, overrides: list[str] = OverOpt,
             encoder: str = typer.Option(None, help="default: bench winner"),
             label_set: str = "geojson", pooling: str = None, fov: float = None):
    """Simulated-pathologist study: cluster review vs labelling random cells at the same number of views."""
    from cytocluster.cluster.graph import kmeans
    from cytocluster.eval.simulate import effort_curve

    cfg, _ = _setup("simulate", config, overrides)
    bd = outputs_dir(cfg, "bench")
    win = json.loads((bd / "bench_winner.json").read_text()) if (bd / "bench_winner.json").exists() else {}
    encoder = encoder or win.get("encoder", cfg.embed.encoder)
    pooling = pooling or win.get("pooling", cfg.embed.pooling)
    df = pd.read_parquet(bd / "sets" / f"{label_set}.parquet")
    fov_tag = "native" if "path" in df.columns else (fov or win.get("fov_um") or cfg.embed.fov_um)
    X = np.load(bd / "emb" / f"{encoder}__{label_set}__fov{fov_tag}.{pooling}.npy").astype(np.float32)
    r = cfg.review
    res = effort_curve(X, df.label.astype(str).to_numpy(), lambda X_, k: kmeans(X_, k, cfg.run.seed)[0],
                       seed=cfg.run.seed, purity_n=int(r.purity_sample), accept_lower=r.purity_accept_lower,
                       reject_upper=r.purity_reject_upper)
    d = outputs_dir(cfg, "simulate")
    res.to_csv(d / f"effort_{encoder}_{label_set}.csv", index=False)
    typer.echo(res[["method", "k", "views", "final_bacc", "final_macro_f1"]].to_string())


@app.command("al-sim")
def al_sim(config: str = ConfigOpt, overrides: list[str] = OverOpt,
           oracle: str = typer.Option("proxy,l1,l2", help="comma list: proxy (expert labels), l1, l2 (cluster ids)"),
           pool: int = typer.Option(30_000, help="cells in the l1/l2 simulation pool (L2-stratified sample)"),
           budgets: str = "24,48,96,192,384", seeds: int = 3, folds: int = 3):
    """Benchmark the review app's active-learning queue against random / Cluster-Margin / TypiClust->margin on
    slide-grouped folds. Writes review/al_sim/<oracle>.csv (+ _summary.csv)."""
    from cytocluster.morph.features import FEATURES
    from cytocluster.review.active import pool_features, sample_pool, typicality
    from cytocluster.review.al_sim import simulate as al_simulate
    from cytocluster.review.al_sim import summarise

    cfg, _ = _setup("al-sim", config, overrides)
    act = cfg.get("active", None) or {}
    cells, Z = _batch_outputs(cfg)
    cl = pd.read_parquet(outputs_dir(cfg, "cluster") / "cells.parquet", columns=["cell_id", "l1", "l2"])
    assert (cl.cell_id.values == cells.cell_id.values).all(), "cluster/batch outputs out of sync"
    cells = cells[["cell_id", "slide_uid"]].assign(l1=cl.l1.astype(str).values, l2=cl.l2.astype(str).values)
    del cl
    n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1))
    out_d = outputs_dir(cfg, "review", "al_sim")
    B = [int(b) for b in budgets.split(",")]
    for o in [s.strip() for s in oracle.split(",") if s.strip()]:
        if o == "proxy":
            pp = outputs_dir(cfg, "labels") / "proxy.parquet"
            if not pp.exists():
                log.warning("no proxy labels (%s): skipping", pp)
                continue
            px = pd.read_parquet(pp, columns=["cell_id", "label"]).drop_duplicates("cell_id")
            pos = np.flatnonzero(cells.cell_id.isin(set(px.cell_id)).to_numpy())
            y = cells.cell_id.iloc[pos].map(dict(zip(px.cell_id, px.label))).to_numpy()
        else:
            pos = sample_pool(cells.l2.to_numpy(), pool, None, int(cfg.run.seed))
            y = cells[o].iloc[pos].to_numpy()
        sub = cells.iloc[pos].reset_index(drop=True)
        mfiles = {u: outputs_dir(cfg, "morph") / f"{u}.parquet" for u in sub.slide_uid.unique()}
        parts = [pd.read_parquet(f, filters=[("cell_id", "in", g.cell_id.tolist())])
                 for u, g in sub.groupby("slide_uid") if (f := mfiles[u]).exists()]
        morph = None
        if parts:
            m = pd.concat(parts).drop_duplicates("cell_id").set_index("cell_id").reindex(sub.cell_id.values)
            morph = m[[c for c in FEATURES if c in m]].to_numpy(np.float64)
        X = pool_features(np.asarray(Z[pos], np.float32), morph, float(act.get("morph_weight", 0.5)))
        typ = typicality(X, int(act.get("density_k", 20)))
        log.info("al-sim %s: %d cells, %d classes, %d slides, %d dims", o, len(X), len(set(y)), sub.slide_uid.nunique(),
                 X.shape[1])
        res = al_simulate(X, typ, y, sub.slide_uid.to_numpy(), B, seeds=tuple(range(seeds)), folds=folds,
                          batch=int(act.get("batch", 24)), cold_start=int(act.get("cold_start", 40)),
                          shares=tuple(act.get("shares", (0.5, 0.25, 0.25))),
                          min_typ_pct=float(act.get("min_typ_pct", 10)), C=float(act.get("C", 1.0)), n_jobs=n_jobs)
        res.to_csv(out_d / f"{o}.csv", index=False)
        sm = summarise(res)
        sm.to_csv(out_d / f"{o}_summary.csv", index=False)
        typer.echo(f"== oracle {o}: {len(X)} cells, {len(set(y))} classes, rare classes/fold "
                   f"{res.n_rare_classes.iloc[0] if len(res) else 0}")
        typer.echo(sm.to_string(index=False))


if __name__ == "__main__":
    app()
