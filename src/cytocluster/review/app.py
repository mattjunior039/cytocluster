"""Pathologist review app (FastAPI + SQLite). Binds to localhost only; reach it from a laptop via an SSH tunnel.

(No ``from __future__ import annotations`` here: FastAPI must resolve the locally imported ``Request`` type.)

Workflow per cluster:
  1. look at typical / boundary / outlier exemplars + morphometric signature + zero-shot suggestions
  2. propose a label (taxonomy or free text), or mark mixed / split / merge-with
  3. purity check: a uniform random batch of member cells; click the ones that do NOT match.
     Wilson 95% CI decides accept / sample more / split.
Every action is appended to an audit log (who, when, what).

Any crop can be shown as the whole crop, the cell only (its detection polygon, slightly grown) or the cell only
scaled to fill the image. The cell-in-slide view is a pan/zoom viewer over Deep Zoom tiles read live from the WSI,
with the detection outlines of the cells in view. The Map tab (when ``review-map`` has been run) is a UMAP of the
clustering with a card for the cell under the pointer.

Slide by slide (when ``review-slides`` has been run): pick a slide, see its cluster composition against the cohort,
its candidates and its share of the label-next queue, then record a slide-level impression. Any cell can be opened
in its whole-slide context (read live from the WSI, so the app must run on the cluster).
"""


import gzip
import io
import json
import os
import sqlite3
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import yaml

from cytocluster.review.stats import purity_decision, wilson_interval

STATIC = Path(__file__).parent / "static"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cluster_label (cluster TEXT, level TEXT, label TEXT, status TEXT, note TEXT,
    reviewer TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS purity_vote (cluster TEXT, cell_id TEXT, label TEXT, agree INTEGER, batch INTEGER,
    reviewer TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS cell_label (cell_id TEXT, label TEXT, context TEXT, reviewer TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS flag (cluster TEXT, kind TEXT, target TEXT, note TEXT, reviewer TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS audit (ts REAL, reviewer TEXT, action TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS custom_class (id TEXT PRIMARY KEY, note TEXT, reviewer TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS slide_review (slide_uid TEXT, status TEXT, impression TEXT, note TEXT, reviewer TEXT,
    ts REAL);
CREATE TABLE IF NOT EXISTS heldout_cell (cell_id TEXT PRIMARY KEY, ord INTEGER);
CREATE TABLE IF NOT EXISTS heldout_label (cell_id TEXT, label TEXT, reviewer TEXT, ts REAL);
"""


class Store:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        with self._con() as c:
            c.executescript(SCHEMA)

    def _con(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def exec(self, sql: str, args=(), audit: tuple[str, str, dict] | None = None):
        with self._con() as c:
            c.execute(sql, args)
            if audit:
                c.execute("INSERT INTO audit VALUES (?,?,?,?)", (time.time(), audit[0], audit[1], json.dumps(audit[2])))

    def query(self, sql: str, args=()) -> list[dict]:
        with self._con() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def df(self, table: str) -> pd.DataFrame:
        with self._con() as c:
            return pd.read_sql_query(f"SELECT * FROM {table}", c)  # noqa: S608 (internal table names only)


def latest_cluster_labels(store: Store) -> pd.DataFrame:
    df = store.df("cluster_label")
    if df.empty:
        return df
    return df.sort_values("ts").groupby("cluster").tail(1)


def cell_labels(store: Store, answered: bool = False) -> dict:
    """{cell_id: label}: purity "agree" votes, overridden by individual cell labels (latest wins). With
    ``answered=False`` the non-class answers ("unsure", "skip") are dropped. Held-out cells are never returned,
    however they were labelled, so they cannot train the queue or propagation."""
    from cytocluster.review.active import NOT_TRAINING

    cells = store.df("cell_label")
    pv = store.df("purity_vote")
    out = {}
    if len(pv):
        agree = pv[pv.agree == 1].sort_values("ts").groupby("cell_id").tail(1)
        out.update(dict(zip(agree.cell_id, agree.label)))
    if len(cells):
        last = cells.sort_values("ts").groupby("cell_id").tail(1)
        out.update(dict(zip(last.cell_id, last.label)))
    for r in store.query("SELECT cell_id FROM heldout_cell"):
        out.pop(r["cell_id"], None)
    return out if answered else {k: v for k, v in out.items() if v and v not in NOT_TRAINING}


def heldout_labels(store: Store) -> pd.DataFrame:
    """Latest blind label per (held-out cell, reviewer), in held-out order."""
    df = store.df("heldout_label")
    if df.empty:
        return pd.DataFrame(columns=["cell_id", "reviewer", "label", "ts", "ord"])
    df = df.sort_values("ts").groupby(["cell_id", "reviewer"]).tail(1)
    order = pd.DataFrame(store.query("SELECT cell_id, ord FROM heldout_cell"), columns=["cell_id", "ord"])
    return df.merge(order, on="cell_id", how="left").sort_values(["reviewer", "ord"]).reset_index(drop=True)


def create_app(bundle_dir: str, db_path: str, taxonomy_path: str, accept_lower: float = 0.80,
               reject_upper: float = 0.60, batch_n: int = 30, active: dict | None = None,
               crops_dir: str | None = None, manifest_path: str | None = None, propagate: dict | None = None,
               detect_dir: str | None = None, mask_dilate_um: float = 1.0):
    """``propagate``: {"dir": all-cell label outputs of this DB, "submit": sbatch argv (or None), "local": argv run as
    a child process when there is no scheduler} for the "Update labels for all cells" button."""
    from fastapi import Body, FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, Response

    from cytocluster.review.active import load_queue
    from cytocluster.review.imaging import cell_only
    from cytocluster.review.slides import META_COLS, SlideReader
    from cytocluster.store.crops import CropReader

    b = Path(bundle_dir)
    clusters = pd.read_parquet(b / "clusters.parquet")
    exemplars = pd.read_parquet(b / "exemplars.parquet")
    pool = pd.read_parquet(b / "purity_pool.parquet")
    crop_index = pd.read_parquet(b / "crop_index.parquet")
    rare = pd.read_parquet(b / "rare.parquet") if (b / "rare.parquet").exists() else pd.DataFrame()
    heldout = pd.read_parquet(b / "heldout.parquet") if (b / "heldout.parquet").exists() else pd.DataFrame()
    neighbours = {lvl: pd.read_parquet(b / f"neighbours_{lvl}.parquet") for lvl in ("l1", "l2")
                  if (b / f"neighbours_{lvl}.parquet").exists()}
    taxonomy = yaml.safe_load(open(taxonomy_path))
    cmap = pd.read_parquet(b / "map.parquet") if (b / "map.parquet").exists() else pd.DataFrame()
    if len(cmap) and "off_jpg" in cmap:   # map cells outside the bundle: their crops come from the map table
        extra = cmap.loc[~cmap.cell_id.isin(crop_index.cell_id) & cmap.off_jpg.notna(),
                         [c for c in crop_index.columns if c in cmap]]
        crop_index = pd.concat([crop_index, extra], ignore_index=True)
    reader = CropReader(crop_index)
    store = Store(db_path)
    if len(heldout):   # registered for good: a later bundle with another sample never releases these for training
        with store._con() as con:
            con.executemany("INSERT OR IGNORE INTO heldout_cell VALUES (?,?)",
                            [(str(c), int(o)) for c, o in zip(heldout.cell_id, heldout.order)])
    held_ids = [str(c) for c in heldout.cell_id] if len(heldout) else []
    held_set = set(held_ids)
    queue = load_queue(b, active)
    slides = SlideReader(b, crops_dir, manifest_path, detect_dir=detect_dir) if (b / "slides.parquet").exists() else None
    app = FastAPI(title="CytoCluster review", docs_url=None, redoc_url=None)
    prop = PropagateRunner(propagate)

    def reviewer(req: Request) -> str:
        return req.headers.get("X-Reviewer") or req.query_params.get("reviewer") or os.environ.get("USER", "unknown")

    def triage() -> dict:
        """Cluster-level triage for the queue: ``junk`` clusters (status junk, or labelled with a skip class) and
        ``keep`` clusters (a real class label), so a real L2 inside a junk L1 stays in the queue."""
        lab = latest_cluster_labels(store)
        if lab.empty or queue is None:
            return {"junk": set(), "keep": set()}
        skip = lab.label.isin(queue.skip_labels) & ~lab.status.isin(["mixed", "skip"])
        junk = (lab.status == "junk") | skip
        keep = lab.label.notna() & ~junk & lab.status.isin(["proposed", "accepted"])
        return {"junk": set(lab.cluster[junk].astype(str)), "keep": set(lab.cluster[keep].astype(str))}

    def _clean(d: dict) -> dict:
        return {k: (None if (isinstance(v, float) and v != v) else v) for k, v in d.items()}

    def purity_state(cluster: str) -> dict:
        lab = latest_cluster_labels(store)
        cur = lab[lab.cluster == cluster]
        label = cur.label.iloc[0] if len(cur) else None
        votes = store.query("SELECT agree FROM purity_vote WHERE cluster=? AND label=?", (cluster, label)) if label else []
        k = sum(v["agree"] for v in votes)
        n = len(votes)
        lo, hi = wilson_interval(k, n)
        return {"label": label, "agree": k, "n": n, "lower": lo, "upper": hi,
                "decision": purity_decision(k, n, accept_lower, reject_upper) if n else "more"}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/taxonomy")
    def get_taxonomy():
        custom = store.query("SELECT id, note FROM custom_class")
        return {"classes": [{"id": c["id"], "group": c.get("group")} for c in taxonomy["classes"]] +
                [{"id": c["id"], "group": "custom"} for c in custom]}

    @app.post("/api/taxonomy")
    def add_class(req: Request, payload: dict = Body(...)):
        cid = str(payload.get("id", "")).strip().lower().replace(" ", "_")
        if not cid:
            raise HTTPException(400, "empty id")
        store.exec("INSERT OR IGNORE INTO custom_class VALUES (?,?,?,?)", (cid, payload.get("note"), reviewer(req), time.time()),
                   audit=(reviewer(req), "add_class", payload))
        return {"ok": True, "id": cid}

    @app.get("/api/clusters")
    def list_clusters(level: str = "l1"):
        df = clusters[clusters.level == level].copy()
        lab = latest_cluster_labels(store)
        df = df.merge(lab[["cluster", "label", "status"]], on="cluster", how="left") if len(lab) else df.assign(label=None, status=None)
        cols = [c for c in ["cluster", "parent", "size", "n_slides", "slide_entropy", "signature", "jaccard", "label",
                            "status", "name1", "p1", "name_status", "flag_single_slide", "flag_unstable", "rare_score_mean", "positive_enrichment", "atypia_mean",
                            "atypia_enrichment"] if c in df]
        return JSONResponse([_clean(r) for r in df[cols].to_dict("records")])

    @app.get("/api/cluster/{cid}")
    def get_cluster(cid: str):
        row = clusters[clusters.cluster == cid]
        if row.empty:
            raise HTTPException(404, cid)
        d = _clean(row.iloc[0].to_dict())
        ex = exemplars[exemplars.cluster == cid].sort_values(["kind", "rank"])
        d["exemplars"] = {k: g.cell_id.tolist() for k, g in ex.groupby("kind")}
        lvl = d["level"]
        if lvl in neighbours:
            nb = neighbours[lvl]
            d["neighbours"] = nb[nb.cluster == cid][["neighbour", "cos_sim"]].to_dict("records")
        if lvl == "l1":
            d["children"] = clusters[(clusters.level == "l2") & (clusters.parent == cid)].cluster.tolist()
        d["history"] = store.query("SELECT * FROM cluster_label WHERE cluster=? ORDER BY ts", (cid,))
        d["flags"] = store.query("SELECT * FROM flag WHERE cluster=? ORDER BY ts", (cid,))
        d["purity"] = purity_state(cid)
        d["predicted"] = prop.cluster(cid, d.get("children") if lvl == "l1" else [cid])
        return JSONResponse(d)

    @app.post("/api/cluster/{cid}/label")
    def set_label(cid: str, req: Request, payload: dict = Body(...)):
        label = payload.get("label")
        status = payload.get("status", "proposed")  # proposed | mixed | junk | skip
        lvl = clusters.loc[clusters.cluster == cid, "level"]
        if lvl.empty:
            raise HTTPException(404, cid)
        store.exec("INSERT INTO cluster_label VALUES (?,?,?,?,?,?,?)",
                   (cid, lvl.iloc[0], label, status, payload.get("note"), reviewer(req), time.time()),
                   audit=(reviewer(req), "label", {"cluster": cid, **payload}))
        return purity_state(cid)

    @app.get("/api/cluster/{cid}/purity_batch")
    def purity_batch(cid: str, n: int = batch_n):
        seen = {r["cell_id"] for r in store.query("SELECT cell_id FROM purity_vote WHERE cluster=?", (cid,))}
        p = pool[(pool.cluster == cid) & (~pool.cell_id.isin(seen))].sort_values("order")
        return {"cells": p.cell_id.head(n).tolist(), "remaining": int(len(p))}

    @app.post("/api/cluster/{cid}/purity")
    def submit_purity(cid: str, req: Request, payload: dict = Body(...)):
        st = purity_state(cid)
        if not st["label"]:
            raise HTTPException(400, "label the cluster before the purity check")
        cells = payload.get("cells", [])
        disagree = set(payload.get("disagree", []))
        batch = int(time.time())
        for c in cells:
            store.exec("INSERT INTO purity_vote VALUES (?,?,?,?,?,?,?)",
                       (cid, c, st["label"], int(c not in disagree), batch, reviewer(req), time.time()))
        store.exec("SELECT 1", audit=(reviewer(req), "purity", {"cluster": cid, "n": len(cells), "disagree": sorted(disagree)}))
        new = purity_state(cid)
        if new["decision"] == "accept":
            store.exec("INSERT INTO cluster_label VALUES (?,?,?,?,?,?,?)",
                       (cid, clusters.loc[clusters.cluster == cid, "level"].iloc[0], new["label"], "accepted",
                        f"purity {new['agree']}/{new['n']} lower={new['lower']:.3f}", reviewer(req), time.time()))
        return new

    @app.post("/api/cluster/{cid}/flag")
    def flag(cid: str, req: Request, payload: dict = Body(...)):
        store.exec("INSERT INTO flag VALUES (?,?,?,?,?,?)", (cid, payload.get("kind"), payload.get("target"),
                                                             payload.get("note"), reviewer(req), time.time()),
                   audit=(reviewer(req), "flag", {"cluster": cid, **payload}))
        return {"ok": True}

    @app.post("/api/cell/{cell_id}/label")
    def label_cell(cell_id: str, req: Request, payload: dict = Body(...)):
        store.exec("INSERT INTO cell_label VALUES (?,?,?,?,?)",
                   (cell_id, payload.get("label"), payload.get("context", "rare"), reviewer(req), time.time()),
                   audit=(reviewer(req), "cell_label", {"cell_id": cell_id, **payload}))
        return {"ok": True}

    @app.get("/api/rare")
    def get_rare(offset: int = 0, n: int = 60, cluster: str | None = None, show_hidden: bool = False):
        df = rare if cluster is None else rare[(rare.l1 == cluster) | (rare.l2 == cluster)]
        lab = store.df("cell_label")
        done = (set(lab.cell_id) if len(lab) else set()) | held_set
        df = df[~df.cell_id.isin(done)] if len(df) else df
        hidden = 0
        if len(df) and queue is not None:
            h = queue.hide(df.cell_id, cell_labels(store))
            hidden = int(h.sum())
            if not show_hidden:
                df = df[~h]
        cells = [_clean(d) for d in df.iloc[offset: offset + n].to_dict("records")] if len(df) else []
        return {"cells": cells, "total": int(len(df)), "hidden": hidden}

    @app.get("/api/al/next")
    def al_next(n: int = 0, exclude: str = "", slide: str = ""):
        if queue is None:
            raise HTTPException(404, "no active-learning pool in this bundle (rerun review-build)")
        labs, tri = cell_labels(store, answered=True), triage()
        b = queue.next(labs, n or None, [e for e in exclude.split(",") if e] + held_ids, slide=slide or None, **tri)
        return {"cells": [_clean(d) for d in b.to_dict("records")], "status": queue.status(labs, cv=False, **tri)}

    @app.get("/api/al/status")
    def al_status():
        if queue is None:
            return {"pool": 0}
        return queue.status(cell_labels(store, answered=True), **triage())

    @app.get("/api/heldout")
    def heldout_list(req: Request):
        """The blind set in fixed order with this reviewer's own labels only (no cluster, score or model output)."""
        if not len(heldout):
            raise HTTPException(404, "no held-out set in this bundle (set review.heldout_n and rerun review-build)")
        lab = heldout_labels(store)
        mine = lab[lab.reviewer == reviewer(req)]
        mine = dict(zip(mine.cell_id, mine.label))
        return {"cells": [{"cell_id": str(c), "label": mine.get(str(c))} for c in heldout.cell_id],
                "done": int(sum(str(c) in mine for c in heldout.cell_id)), "total": int(len(heldout))}

    @app.post("/api/heldout/{cell_id}")
    def heldout_label(cell_id: str, req: Request, payload: dict = Body(...)):
        if cell_id not in held_set:
            raise HTTPException(404, f"{cell_id} is not a held-out cell")
        if not payload.get("label"):
            raise HTTPException(400, "label required")
        store.exec("INSERT INTO heldout_label VALUES (?,?,?,?)", (cell_id, payload["label"], reviewer(req), time.time()),
                   audit=(reviewer(req), "heldout_label", {"cell_id": cell_id, "label": payload["label"]}))
        return {"ok": True}

    def crop_row(cell_id: str):
        if cell_id in reader.index.index:
            return reader.index.loc[cell_id]
        r = slides.crop_row(cell_id) if slides is not None else None   # slide galleries: the full crop store
        if r is None:
            raise HTTPException(404, cell_id)
        return r

    def crop_bytes(r, kind: str) -> bytes | None:
        key = kind.replace(".", "_")
        if f"off_{key}" not in r or pd.isna(r[f"off_{key}"]):
            return None
        return reader._read(os.path.join(r.shard_dir, r.shard), r[f"off_{key}"], r[f"len_{key}"])

    masked: OrderedDict = OrderedDict()
    masked_lock = threading.Lock()

    @app.get("/img/{cell_id}.jpg")
    def img(cell_id: str, kind: str = "jpg", view: str = ""):
        """``view``: "" whole crop | "cell" cell only | "fit" cell only, scaled to fill (no mask: whole crop)."""
        r = crop_row(cell_id)
        hdr = {"Cache-Control": "max-age=86400"}
        if view in ("cell", "fit") and kind == "jpg":
            with masked_lock:
                data = masked.get((cell_id, view))
            if data is None:
                jpg, mask = crop_bytes(r, "jpg"), crop_bytes(r, "mask.png")
                if jpg is None:
                    raise HTTPException(404, kind)
                if mask is None:
                    return Response(jpg, media_type="image/jpeg", headers={**hdr, "X-Cell-Mask": "none"})
                mpp = float(r["crop_mpp"]) if "crop_mpp" in r and pd.notna(r["crop_mpp"]) else 96 / 336
                data = cell_only(jpg, mask, int(round(mask_dilate_um / mpp)), fit=view == "fit")
                with masked_lock:
                    masked[(cell_id, view)] = data
                    while len(masked) > 4000:
                        masked.popitem(last=False)
            return Response(data, media_type="image/jpeg", headers=hdr)
        data = crop_bytes(r, kind)
        if data is None:
            raise HTTPException(404, kind)
        return Response(data, media_type="image/png" if kind.endswith("png") else "image/jpeg", headers=hdr)

    @app.get("/js/{name}")
    def js(name: str):
        p = STATIC / name
        if "/" in name or "\\" in name or name.startswith(".") or not name.endswith(".js") or not p.is_file():
            raise HTTPException(404, name)
        return FileResponse(p, media_type="text/javascript", headers={"Cache-Control": "no-cache"})

    @app.get("/vendor/{name}")
    def vendor(name: str):
        p = STATIC / "vendor" / name
        if "/" in name or "\\" in name or name.startswith(".") or not p.is_file():
            raise HTTPException(404, name)
        return FileResponse(p, headers={"Cache-Control": "max-age=86400"})

    def need_slides():
        if slides is None:
            raise HTTPException(404, "no slide tables in this bundle (run review-slides)")
        return slides

    def need_uid(uid: str):
        if uid not in need_slides().slides.index:
            raise HTTPException(404, uid)
        return uid

    def slide_reviews() -> pd.DataFrame:
        df = store.df("slide_review")
        return df.sort_values("ts").groupby("slide_uid").tail(1).set_index("slide_uid") if len(df) else df

    @app.get("/api/slides")
    def list_slides():
        s = need_slides().slides.copy()
        rv = slide_reviews()
        s["status"] = s.slide_uid.map(rv.status).fillna("") if len(rv) else ""
        s["impression"] = s.slide_uid.map(rv.impression).fillna("") if len(rv) else ""
        lab = store.df("cell_label")
        done = lab.cell_id.astype(str).str.rsplit("_", n=1).str[0].value_counts() if len(lab) else pd.Series(dtype=int)
        s["cell_labels"] = s.slide_uid.map(done).fillna(0).astype(int)
        return {"slides": [_clean(d) for d in s.to_dict("records")]}

    @app.get("/api/slide/{uid}")
    def get_slide(uid: str):
        sr = need_slides()
        need_uid(uid)
        comp = sr.comp[sr.comp.slide_uid == uid].sort_values("n", ascending=False)
        lab = latest_cluster_labels(store)
        if len(lab):
            last = lab.set_index("cluster")
            comp = comp.assign(label=comp.l2.map(last.label), status=comp.l2.map(last.status))
        names = clusters.set_index("cluster")
        if "name" in names:
            comp = comp.assign(name=comp.l2.map(names.name))
        cand = rare[rare.cell_id.astype(str).str.startswith(uid + "_")] if len(rare) else rare
        rv = store.query("SELECT * FROM slide_review WHERE slide_uid=? ORDER BY ts", (uid,))
        pool = int((queue.slide_of() == uid).sum()) if queue is not None else 0
        return {"slide": _clean(sr.slides.loc[uid].to_dict()), "composition": [_clean(d) for d in comp.to_dict("records")],
                "candidates": [_clean(d) for d in cand.to_dict("records")], "reviews": rv, "al_pool": pool,
                **prop.slide(uid)}

    @app.get("/api/slide/{uid}/cells")
    def slide_cells(uid: str, l2: str = "", n: int = 48, seed: int = 0):
        d = need_slides().cells(need_uid(uid))
        d = d[d.l2.astype(str) == l2] if l2 else d
        d = d.sample(min(n, len(d)), random_state=seed) if len(d) else d
        return {"cells": [_clean(r) for r in d.to_dict("records")], "total": int(len(d))}

    @app.get("/api/slide/{uid}/points")
    def slide_points(uid: str, l2: str = "", what: str = ""):
        sr = need_slides()
        d = sr.cells(need_uid(uid))
        if what == "candidates":
            ids = set(rare.cell_id[rare.cell_id.astype(str).str.startswith(uid + "_")]) if len(rare) else set()
            mask = d.cell_id.isin(ids)
        elif l2:
            mask = d.l2.astype(str) == l2
        else:
            mask = pd.Series(True, index=d.index)
        return {"points": sr.points(uid, mask.to_numpy())}

    @app.get("/api/slide/{uid}/thumb.jpg")
    def slide_thumb(uid: str):
        p = need_slides().thumb(uid)
        if p is None:
            raise HTTPException(404, uid)
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/slide/{uid}/review")
    def review_slide(uid: str, req: Request, payload: dict = Body(...)):
        need_uid(uid)
        row = (uid, payload.get("status", "reviewed"), payload.get("impression", ""), payload.get("note", ""))
        store.exec("INSERT INTO slide_review VALUES (?,?,?,?,?,?)", (*row, reviewer(req), time.time()),
                   audit=(reviewer(req), "slide_review", {"slide_uid": uid, **payload}))
        return {"ok": True}

    @app.get("/api/slide/{uid}/tiles/{level}/{col}_{row}.jpg")
    def slide_tile(uid: str, level: int, col: int, row: int):
        sr = need_slides()
        need_uid(uid)
        try:
            data = sr.tile(uid, level, col, row)
        except Exception as e:  # noqa: BLE001 - unreadable slide region
            raise HTTPException(500, f"could not read slide: {e}") from e
        if data is None:
            raise HTTPException(404, "no such tile")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/slide/{uid}/polygons")
    def slide_polygons(uid: str, x0: float = 0, y0: float = 0, x1: float = 0, y1: float = 0, tol: float = 1.0,
                       cell: str | None = None, blind: bool = False, limit: int = 4000):
        """Detection outlines (level-0 px) of the cells in a rectangle, or of one ``cell``."""
        sr = need_slides()
        need_uid(uid)
        if cell is None and (x1 - x0) * (y1 - y0) > 4e8:   # ~5 mm2 at 0.25 um/px: zoom in first
            return {"cells": [], "too_large": True}
        p = sr.polygons(uid, x0, y0, x1, y1, tol, min(max(1, limit), 8000), cell, blind)
        if p is None:
            return {"cells": [], "available": False}
        return {"cells": p, "available": True}

    map_cache: dict = {}

    def map_slide_meta(uids: list[str]) -> dict:
        """Manifest fields of the map's slides (scanner, stain profile, ...) as {field: [value per slide]}."""
        man = slides.manifest if slides is not None else pd.DataFrame()
        if not len(man) and manifest_path and Path(manifest_path).exists():
            man = pd.read_parquet(manifest_path).set_index("slide_uid")
        out = {}
        for c in META_COLS:
            if c in man:
                v = man[c].reindex(uids)
                out[c] = [None if (x is None or x != x or str(x) in ("", "None", "nan")) else str(x) for x in v]
        return out

    @app.get("/api/map")
    def get_map():
        """Points of the Map tab as columns (gzip JSON, built once)."""
        if not len(cmap):
            raise HTTPException(404, "no map in this bundle (run review-map)")
        if "gz" not in map_cache:
            m = cmap
            cat = {c: pd.Categorical(m[c].astype(str)) for c in ("slide_uid", "l1", "l2")}
            r3 = lambda c: [None if v != v else round(float(v), 4) for v in m[c]] if c in m else None  # noqa: E731
            body = {"n": len(m), "ids": m.cell_id.astype(str).tolist(), "x": [round(float(v), 5) for v in m.x],
                    "y": [round(float(v), 5) for v in m.y],
                    **({k: [round(float(v), 4) for v in m[k]] for k in ("x3", "y3", "z3")}
                       if {"x3", "y3", "z3"} <= set(m.columns) and m.x3.notna().all() else {}),
                    "slides": list(cat["slide_uid"].categories), "s": cat["slide_uid"].codes.tolist(),
                    "l1s": list(cat["l1"].categories), "l1": cat["l1"].codes.tolist(),
                    "l2s": list(cat["l2"].categories), "l2": cat["l2"].codes.tolist(),
                    "src": m.src.astype(str).tolist() if "src" in m else None,
                    "atypia": r3("atypia_score"), "rare": r3("rare_score"),
                    "area": [None if v != v else int(round(float(v))) for v in m.area_um2] if "area_um2" in m else None,
                    "smeta": map_slide_meta(list(cat["slide_uid"].categories)),
                    "meta": json.loads((b / "map.json").read_text()) if (b / "map.json").exists() else {}}
            map_cache["gz"] = gzip.compress(json.dumps(body, separators=(",", ":")).encode(), 6)
        return Response(map_cache["gz"], media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})

    @app.get("/api/map/labels")
    def map_labels():
        """Current reviewer labels of the map's cells and the latest cluster labels."""
        ids = set(cmap.cell_id.astype(str)) if len(cmap) else set()
        lab = cell_labels(store, answered=False)
        lc = latest_cluster_labels(store)
        clus = {str(r.cluster): {"label": r.label, "status": r.status} for r in lc.itertuples()} if len(lc) else {}
        return {"cells": {k: v for k, v in lab.items() if k in ids}, "clusters": clus}

    @app.get("/api/cell/{cell_id}/info")
    def cell_info(cell_id: str):
        c = need_slides().cell(cell_id)
        if c is None:
            raise HTTPException(404, cell_id)
        lab = store.query("SELECT label, reviewer, ts FROM cell_label WHERE cell_id=? ORDER BY ts", (cell_id,))
        return {**c, "labels": lab}

    @app.get("/api/cell/{cell_id}/where")
    def cell_where(cell_id: str):
        """Where a cell is, and nothing else (the held-out viewer is blind to cluster and scores)."""
        c = need_slides().cell(cell_id)
        if c is None:
            raise HTTPException(404, cell_id)
        return {k: c.get(k) for k in ("slide_uid", "cx", "cy", "slide_w", "slide_h", "mpp", "max_level", "tiles")}

    @app.get("/api/cell/{cell_id}/context.jpg")
    def cell_context(cell_id: str, fov: float = 150, px: int = 512):
        fov, px = min(max(fov, 20.0), 2000.0), min(max(px, 128), 1024)
        try:
            data = need_slides().context(cell_id, fov, px)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001 - unreadable slide region
            raise HTTPException(500, f"could not read slide: {e}") from e
        if data is None:
            raise HTTPException(404, cell_id)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/propagate")
    def propagate_status():
        return prop.status()

    @app.post("/api/propagate")
    def propagate_start(req: Request):
        st = prop.status()
        if st["state"] in ("pending", "running"):
            return st
        if not st["available"]:
            raise HTTPException(400, "updating labels is not available on this server")
        try:
            prop.start()
        except Exception as e:  # noqa: BLE001 - scheduler refused the job
            raise HTTPException(500, f"could not start the update: {e}") from e
        store.exec("INSERT INTO audit VALUES (?,?,?,?)", (time.time(), reviewer(req), "propagate", json.dumps(prop.job)))
        return prop.status()

    @app.get("/api/export")
    def export():
        buf = io.StringIO()
        latest_cluster_labels(store).to_csv(buf, index=False)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=cluster_labels.csv"})

    @app.get("/api/progress")
    def progress():
        lab = latest_cluster_labels(store)
        tot = clusters.groupby("level").size().to_dict()
        acc = lab[lab.status == "accepted"].groupby("level").size().to_dict() if len(lab) else {}
        cells_acc = int(clusters[clusters.cluster.isin(lab[lab.status == "accepted"].cluster)].query("level=='l2'")["size"].sum()) if len(lab) else 0
        return {"clusters": tot, "accepted": acc, "cells_in_accepted_l2": cells_acc,
                "purity_votes": len(store.query("SELECT 1 FROM purity_vote")),
                "cell_labels": len(store.query("SELECT 1 FROM cell_label")),
                "slides_reviewed": int(len(slide_reviews())), "slides": int(len(slides.slides)) if slides else 0,
                "heldout": int(len(heldout))}

    app.state.store = store
    return app


class PropagateRunner:
    """Starts ``cytocluster propagate`` for this review DB (a SLURM job, or a child process without a scheduler),
    tracks it, and serves its results (``status.json`` + summary tables, reloaded when they change)."""

    def __init__(self, cfg: dict | None):
        cfg = cfg or {}
        self.dir = Path(cfg["dir"]) if cfg.get("dir") else None
        self.submit, self.local = cfg.get("submit"), cfg.get("local")
        self.job: dict = {}
        self._proc = None
        self._key, self._res = None, None
        jf = self.dir / "current_job.json" if self.dir else None
        if jf and jf.exists() and not str(json.loads(jf.read_text()).get("job", "")).startswith("local-"):
            self.job = json.loads(jf.read_text())   # a SLURM job submitted before this server restarted

    def results(self) -> dict | None:
        st = self.dir / "status.json" if self.dir else None
        if st is None or not st.exists():
            return None
        key = st.stat().st_mtime_ns
        if key != self._key:
            rd = lambda k: pd.read_parquet(self.dir / f"{k}.parquet") if (self.dir / f"{k}.parquet").exists() \
                else pd.DataFrame()  # noqa: E731
            self._res = {"status": json.loads(st.read_text()), "slide_labels": rd("slide_labels"),
                         "cluster_model": rd("cluster_model"), "check": rd("check")}
            self._key = key
        return self._res

    def _queue_state(self) -> str | None:
        job = str(self.job.get("job", ""))
        if self._proc is not None:
            return "running" if self._proc.poll() is None else None
        try:
            r = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return "running"   # cannot tell; assume still going
        st = r.stdout.strip().lower() if r.returncode == 0 else ""
        return None if not st or st in ("completed", "failed", "cancelled", "timeout") else (
            "pending" if st == "pending" else "running")

    def status(self) -> dict:
        r = self.results()
        last = r["status"] if r else None
        state = "done" if last else "none"
        if self.job and not (last and str(last.get("job")) == str(self.job["job"])
                             and last.get("finished", 0) >= self.job["ts"]):
            q = self._queue_state()
            state = q or "failed"
        return {"available": bool(self.dir and (self.submit or self.local)), "state": state, "job": self.job or None,
                "last": last}

    def start(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))}
        if self.submit:
            r = subprocess.run(self.submit, capture_output=True, text=True, timeout=60, env=env)
            if r.returncode:
                raise RuntimeError((r.stderr or r.stdout).strip()[-500:])
            job = r.stdout.strip().split(";")[0]
            self.job, self._proc = {"job": job, "ts": time.time(), "log": str(self.dir / f"job_{job}.out")}, None
        else:
            job = f"local-{uuid.uuid4().hex[:8]}"
            log_path = self.dir / f"job_{job}.out"
            with open(log_path, "w") as fh:
                self._proc = subprocess.Popen(self.local, stdout=fh, stderr=subprocess.STDOUT,
                                              env={**env, "CC_PROPAGATE_JOB": job})
            self.job = {"job": job, "ts": time.time(), "log": str(log_path)}
        (self.dir / "current_job.json").write_text(json.dumps(self.job))

    def slide(self, uid: str) -> dict:
        r = self.results()
        if not r:
            return {"predicted": None, "check": []}
        sl, ck = r["slide_labels"], r["check"]
        pr = sl[sl.slide_uid == uid] if len(sl) else sl
        ck = ck[ck.slide_uid == uid] if len(ck) else ck
        clean = lambda df: [{k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}  # noqa: E731
                            for d in df.to_dict("records")]
        return {"predicted": {"finished": r["status"].get("finished"), "rows": clean(pr.drop(columns="slide_uid"))},
                "check": clean(ck)}

    def cluster(self, cid: str, l2s: list | None) -> dict | None:
        r = self.results()
        if not r or not len(r["cluster_model"]) or not l2s:
            return None
        cm = r["cluster_model"]
        g = cm[cm.l2.astype(str).isin([str(x) for x in l2s])].groupby("label", dropna=False).n.sum()
        g = g.sort_values(ascending=False)
        tot = int(g.sum())
        return {"finished": r["status"].get("finished"), "n": tot,
                "rows": [{"label": None if pd.isna(k) else k, "n": int(v), "frac": v / tot} for k, v in g.items()]}


def junk_clusters(db_path: str) -> list[str]:
    """Clusters whose latest decision is Debris/artifact."""
    lab = latest_cluster_labels(Store(db_path))
    return lab[lab.status == "junk"].cluster.astype(str).tolist() if len(lab) else []


def export_labels(db_path: str) -> tuple[dict, dict]:
    """(accepted cluster labels {cluster: label}, cell labels {cell_id: label}) for propagation."""
    store = Store(db_path)
    lab = latest_cluster_labels(store)
    cl = dict(zip(lab[lab.status == "accepted"].cluster, lab[lab.status == "accepted"].label)) if len(lab) else {}
    return cl, cell_labels(store)
