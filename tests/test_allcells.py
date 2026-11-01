import numpy as np
import pandas as pd

from cytocluster.propagate.allcells import label_all_cells


def _blobs(seed=0, per=400, d=16):
    """Three well-separated classes; each class is split into two L2 clusters on two slides."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, d)) * 4
    Z = np.concatenate([centres[k] + rng.normal(size=(per, d)) for k in range(3)]).astype(np.float32)
    truth = np.repeat(np.array(["A", "B", "C"]), per)
    half = np.tile(np.repeat([0, 1], per // 2), 3)
    meta = pd.DataFrame({"cell_id": [f"S{i % 2}_{i}" for i in range(len(Z))], "slide_uid": [f"S{i % 2}" for i in
                                                                                           range(len(Z))],
                         "l2": [f"{t}.{h}" for t, h in zip(truth, half)]})
    return Z, meta, truth


def test_cluster_and_cell_labels_reach_every_cell():
    Z, meta, truth = _blobs()
    # A and B are labelled as clusters (one sub-cluster each); C only through 6 reviewed cells
    cells = {meta.cell_id[i]: "C" for i in np.flatnonzero(truth == "C")[:6]}
    out, tables, summ = label_all_cells(Z, meta, {"A.0": "A", "B.1": "B"}, cells, per_cluster=50, chunk=500)
    assert out.cell_id.equals(meta.cell_id)
    assert (out.label.astype(str).to_numpy() == truth).mean() > 0.97
    assert set(out.source) == {"propagated", "cluster_review", "cell_review"}
    assert summ["by_source"]["cell_review"] == 6 and summ["by_source"]["cluster_review"] == 400
    assert summ["model"] and summ["labelled_frac"] > 0.97 and out.confidence.notna().mean() > 0.97
    sl = tables["slide_labels"]
    assert sl.groupby("slide_uid").n.sum().to_dict() == {"S0": 600, "S1": 600}
    cm = tables["cluster_model"]
    assert cm.groupby("l2").n.sum().eq(200).all() and (cm[cm.l2 == "C.1"].label == "C").all()


def test_wrong_labels_are_flagged_for_review():
    Z, meta, truth = _blobs(seed=1)
    # cluster A.1 mislabelled as B; one reviewed cell of A mislabelled as C among correct ones
    cl = {"A.0": "A", "A.1": "B", "B.0": "B", "B.1": "B", "C.0": "C"}
    idx = np.concatenate([np.flatnonzero(truth == k)[:25] for k in "ABC"])
    cells = {meta.cell_id[i]: truth[i] for i in idx}
    bad = meta.cell_id[idx[0]]
    cells[bad] = "C"
    out, tables, summ = label_all_cells(Z, meta, cl, cells, per_cluster=30, suspect_p=0.8, check_per_slide=500)
    # reviewed-cell label wins even when wrong, but the model disagrees and it is flagged
    assert out.set_index("cell_id").label[bad] == "C" and out.set_index("cell_id").model_label[bad] == "A"
    flagged = out[out.suspect]
    assert len(flagged) > 50 and (flagged.cell_id.map(dict(zip(meta.cell_id, meta.l2))) == "A.1").mean() > 0.9
    chk = tables["check"]
    assert chk.cell_id.is_unique and set(chk.why) >= {"model disagrees with the cluster label"}
    assert summ["n_suspect"] == len(flagged)


def test_without_two_classes_only_cluster_cells_are_labelled():
    Z, meta, truth = _blobs(seed=2, per=100)
    out, tables, summ = label_all_cells(Z, meta, {"A.0": "A"}, {}, per_cluster=20)
    assert not summ["model"] and summ["by_source"]["cluster_review"] == 50
    assert out.label.notna().sum() == 50 and out.model_label.isna().all() and not out.suspect.any()
    assert tables["cluster_model"].empty
