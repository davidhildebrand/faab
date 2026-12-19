"""T-bar-level comparison of hand-labeled cutouts with the synapse predictions (no cell ids needed).

For boxes whose labels are presynaptic-site POINTS only (the 46 older cutout states = 40 distinct boxes), plus the
vendor's annotated boxes (their 'pre' layer) as a calibration against compare_annotations.py's cell-based result.

Per box and distance R (default 250 / 500 / 1000 nm; a correct prediction's presynaptic point sits median 141 nm,
p95 482 nm from the hand T-bar, from the vendor boxes):
  found      = hand presynaptic sites with a predicted presynaptic point within R            (recall-like)
  explained  = predicted synapses inside the box with a hand site within R                   (precision-like)
  chance_*   = the same for random points / random label sets placed uniformly in the box (dense boxes make
               'something within 1 um' likely by chance, so read found/explained against these)
for both prediction tables: 'synapses' (v1, 250311_v1, positions in nm; one read-only spatial query_table per box,
5 s apart, cached) and synapses_v2 (local snapshot static.parquet, voxels; network-free).

Usage: tbar_compare.py OLD_STATES_DIR VENDOR_STATES_DIR [R_nm,R_nm,...]
  OLD_STATES_DIR    cached state JSONs of the older cutouts (one <state id>.json each)
  VENDOR_STATES_DIR cached vendor states (figures/cutouts/annotated_states)
Writes figures/cutouts/<stamp>_tbar_compare.tsv (per box) and _tbar_compare_summary.tsv.
"""
import datetime
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from faab.clients.cave import client, throttle
from faab.config import TMP, fig
from faab.synsnap import ROOT

NM = np.array([16.0, 16.0, 45.0])
PAD = 20  # voxels around each box for the prediction search (labels on the box edge)
V1_CACHE = os.path.join(TMP, "cutout_v1")
LABEL_LAYER = re.compile(r"pre", re.I)  # 'presynaptic sites', 'additional presynaptic sites', 'pre'
SEED = 20261219


def boxes_from_states(d, vendor):
    """{box key: dict(lo, hi, states, labels (n x 3 voxels), source)}; labels = points in pre-named layers inside the box
    (deduplicated to 1 voxel), plus the presynaptic ends of line labels if a box has lines only."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        sid = os.path.basename(p)[:-5]
        st = json.load(open(p))
        bx, pts, lines = [], [], []
        for L in st.get("layers", []):
            if L.get("type") != "annotation":
                continue
            for a in L.get("annotations", []):
                t = a.get("type")
                if t == "axis_aligned_bounding_box":
                    A, B = np.array(a["pointA"], float), np.array(a["pointB"], float)
                    bx.append((np.minimum(A, B), np.maximum(A, B)))
                elif t == "point" and LABEL_LAYER.search(L.get("name", "")):
                    pts.append(np.array(a["point"], float))
                elif t == "line":
                    lines.append(np.array(a["pointA"], float))
        for lo, hi in bx:
            k = tuple(np.round(lo).astype(int)) + tuple(np.round(hi).astype(int))
            b = out.setdefault(k, dict(lo=lo, hi=hi, states=[], pts={}, lines={}, source="vendor" if vendor else "older"))
            b["states"].append(sid)
            for P, store in ((pts, b["pts"]), (lines, b["lines"])):
                for q in P:
                    if np.all(q >= lo) and np.all(q <= hi):
                        store.setdefault(tuple(np.round(q).astype(int)), q)
    for b in out.values():
        src = b["pts"] if b["pts"] else b["lines"]
        b["labels"] = np.array(list(src.values()), float).reshape(-1, 3)
        b["label_kind"] = "points" if b["pts"] else ("line pre ends" if b["lines"] else "none")
    return out


def v1_for(boxes):
    os.makedirs(V1_CACHE, exist_ok=True)
    c, t, res = None, 0.0, {}
    for k, b in boxes.items():
        f = os.path.join(V1_CACHE, f"{'_'.join(map(str, k))}.parquet")
        if not os.path.exists(f):
            c = c or client()
            lo_nm, hi_nm = ((b["lo"] - PAD) * NM).tolist(), ((b["hi"] + PAD) * NM).tolist()
            t = throttle(t, 5)
            df = None
            for attempt in range(2):
                try:
                    df = c.materialize.query_table("synapses", filter_spatial_dict={"pre_pt_position": [lo_nm, hi_nm]},
                                                   select_columns=["id", "pre_pt_position", "post_pt_position"],
                                                   split_positions=True)
                    break
                except Exception as e:  # one retry after a long back-off, then stop
                    print("v1 query failed:", type(e).__name__, str(e)[:200])
                    if attempt == 0:
                        time.sleep(120)
            if df is None:
                raise SystemExit("v1 query failed twice; stopping")
            df[[x for x in df.columns if x.startswith(("pre_pt_position", "post_pt_position"))]].to_parquet(f)
            print(f"v1 box {k[:3]}: {len(df)}", flush=True)
        d = pd.read_parquet(f)
        res[k] = d[sorted(x for x in d.columns if x.startswith("pre_pt_position"))].to_numpy(float)  # nm
    return res


def v2_for(boxes, G=100):
    cells = set()
    for b in boxes.values():
        a, z = ((b["lo"] - PAD) // G).astype(int), ((b["hi"] + PAD) // G).astype(int)
        for x in range(a[0], z[0] + 1):
            for y in range(a[1], z[1] + 1):
                for w in range(a[2], z[2] + 1):
                    cells.add((x << 42) | (y << 21) | w)
    cells = np.array(sorted(cells), np.int64)
    pf = pq.ParquetFile(os.path.join(ROOT, "static.parquet"))
    parts = []
    for g in range(pf.metadata.num_row_groups):
        tb = pf.read_row_group(g, columns=["pre_x", "pre_y", "pre_z"]).to_pandas()
        x, y, z = (tb[c].to_numpy().astype(np.int64) for c in ("pre_x", "pre_y", "pre_z"))
        parts.append(tb[np.isin(((x // G) << 42) | ((y // G) << 21) | (z // G), cells)])
    P = pd.concat(parts, ignore_index=True)[["pre_x", "pre_y", "pre_z"]].to_numpy(float)
    res = {}
    for k, b in boxes.items():
        m = np.all((P >= b["lo"] - PAD) & (P <= b["hi"] + PAD), axis=1)
        res[k] = P[m] * NM
    return res


def score(lab_nm, pred_nm, lo_nm, hi_nm, Rs, rng, n_null=50):
    """found / explained fractions at each R, with chance levels from uniform random points in the box."""
    out = {}
    inside = np.all((pred_nm >= lo_nm) & (pred_nm <= hi_nm), axis=1) if len(pred_nm) else np.zeros(0, bool)
    Tp = cKDTree(pred_nm) if len(pred_nm) else None
    Tl = cKDTree(lab_nm) if len(lab_nm) else None
    dl = Tp.query(lab_nm)[0] if Tp is not None and len(lab_nm) else np.full(len(lab_nm), np.inf)
    dp = Tl.query(pred_nm[inside])[0] if Tl is not None and inside.any() else np.zeros(0)
    rnd = rng.uniform(lo_nm, hi_nm, size=(2000, 3))
    dr = Tp.query(rnd)[0] if Tp is not None else np.full(len(rnd), np.inf)
    # random label sets of the same size -> fraction of in-box predictions near one
    dnull = []
    for _ in range(n_null if len(lab_nm) and inside.any() else 0):
        Tr = cKDTree(rng.uniform(lo_nm, hi_nm, size=(len(lab_nm), 3)))
        dnull.append(Tr.query(pred_nm[inside])[0])
    for R in Rs:
        out[f"found_{R}"] = int((dl <= R).sum())
        out[f"explained_{R}"] = int((dp <= R).sum())
        out[f"chance_found_{R}"] = float((dr <= R).mean())
        out[f"chance_expl_{R}"] = float(np.mean([(d <= R).mean() for d in dnull])) if dnull else np.nan
    out["pred_in_box"] = int(inside.sum())
    return out


def main():
    old_dir, vendor_dir = sys.argv[1], sys.argv[2]
    Rs = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [250, 500, 1000]
    boxes = boxes_from_states(old_dir, vendor=False)
    boxes.update(boxes_from_states(vendor_dir, vendor=True))
    print(f"{len(boxes)} boxes ({sum(b['source'] == 'vendor' for b in boxes.values())} vendor)")
    v1, v2 = v1_for(boxes), v2_for(boxes)
    rng = np.random.default_rng(SEED)
    rows = []
    for k, b in boxes.items():
        lab = b["labels"] * NM
        lo_nm, hi_nm = b["lo"] * NM, b["hi"] * NM
        ctr = np.round((b["lo"] + b["hi"]) / 2).astype(int)
        r = dict(box_center_vox=", ".join(map(str, ctr)), source=b["source"], region="",
                 states=";".join(b["states"]), label_kind=b["label_kind"], hand_sites=len(lab))
        for tag, P in (("v1", v1[k]), ("v2", v2[k])):
            for kk, v in score(lab, P, lo_nm, hi_nm, Rs, rng).items():
                r[f"{tag}_{kk}"] = v
        rows.append(r)
    S = pd.DataFrame(rows)
    # region of each box center from the neuropil meshes (faab.ol_meshes: LA/ME/LO/LOP per side, else OL / CB)
    from faab.ol_meshes import assign
    ctr_um = np.array([[float(v) for v in s.split(",")] for s in S.box_center_vox]) * NM / 1000.0
    S["neuropil"] = assign(ctr_um)
    S["region"] = np.where(S.neuropil.str.contains("_"), "optic lobe", "central brain")
    summ = []
    for (src, reg), g in list(S.groupby(["source", "region"])) + [(("older", "all"), S[S.source == "older"])]:
        for tag in ("v1", "v2"):
            for R in Rs:
                n_lab, n_pred = g.hand_sites.sum(), g[f"{tag}_pred_in_box"].sum()
                w_lab = g.hand_sites / max(n_lab, 1)
                w_pred = g[f"{tag}_pred_in_box"] / max(n_pred, 1)
                summ.append(dict(source=src, region=reg, table=tag, R_nm=R, boxes=len(g), hand_sites=int(n_lab),
                                 pred_in_box=int(n_pred),
                                 found=round(g[f"{tag}_found_{R}"].sum() / max(n_lab, 1), 3),
                                 found_chance=round(float((g[f"{tag}_chance_found_{R}"] * w_lab).sum()), 3),
                                 explained=round(g[f"{tag}_explained_{R}"].sum() / max(n_pred, 1), 3),
                                 explained_chance=round(float((g[f"{tag}_chance_expl_{R}"].fillna(0) * w_pred).sum()), 3)))
    M = pd.DataFrame(summ)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dd%H%M%StUTC")
    S.to_csv(fig(f"cutouts/{stamp}_tbar_compare.tsv"), sep="\t", index=False)
    M.to_csv(fig(f"cutouts/{stamp}_tbar_compare_summary.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(M.to_string(index=False))
    cols = ["box_center_vox", "source", "neuropil", "label_kind", "hand_sites"] + \
           [f"{t}_{x}" for t in ("v1", "v2") for x in ("pred_in_box", "found_500", "explained_500")] + \
           ["v2_chance_found_500", "v2_chance_expl_500"]
    print(S[cols].round(2).to_string(index=False))
    print("written", fig(f"cutouts/{stamp}_tbar_compare.tsv"))


if __name__ == "__main__":
    main()
