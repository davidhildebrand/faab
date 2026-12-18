"""Compare manually annotated synapse cutouts with the automatic synapse predictions (synapses_v2).

Input: annotated Neuroglancer states in the vendor layout (David 2026-12-06): a 'box' layer (one axis-aligned box), a
'pre' point layer (every presynaptic T-bar in the box), a 'ground truth' line layer (T-bar -> each postsynaptic
partner), an optional segmentation layer naming the box's target cell (here 'R7 in the box'), and annotation
descriptions such as 'lower confidence' / 'low confidence' and 'box borderline' / 'box boundary' (a line inherits its
T-bar's description).

Method, per box (read-only CAVE: one live spatial synapse query per box, >= 3 s apart, plus one get_roots call for the
roots under all manual points; supervoxels at points come from the cached cloudvolume lookup):
1. Manual synapses = the lines; each is assigned to the nearest T-bar point; the presynaptic and postsynaptic roots are
   read at the line's two ends (presynaptic falls back to the T-bar point).
2. Predicted synapses = synapses_v2 rows whose centre lies in the box (fetched with a 1 um margin so manual synapses at
   the box edge can still find their prediction).
3. A prediction matches a manual synapse when both name the same presynaptic and the same postsynaptic cell (roots
   now) and the prediction's presynaptic point is within TOL_PRE of the manual T-bar end; where a manual end sits on no
   segment (0), the postsynaptic point must be within TOL_POST instead. One-to-one, closest pairs first.
4. Recall = matched / manual, precision = matched predictions / predictions in the box; also per T-bar (found = any
   matching prediction), for the target cell only, and without low-confidence or borderline manual synapses.
Outputs figures/cutouts/<stamp>_annotation_compare.tsv (one row per box), _pairs.tsv (every manual and predicted
synapse with its match), and one review link spec per box (_review_<box>_spec.json) for faab.nglink.

Usage: compare_annotations.py BOX=STATE_ID [BOX=STATE_ID ...] [--tol-pre=NM] [--tol-post=NM]"""
import datetime
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from faab.clients.cave import client as cave_client, supervoxels_at_xyz, throttle
from faab.config import VOX, fig
from faab.partners.sheet import utc_stamp

TOL_PRE, TOL_POST, MARGIN_NM = 1000.0, 500.0, 1000.0
for a in sys.argv[1:]:
    if a.startswith("--tol-pre="):
        TOL_PRE = float(a.split("=", 1)[1])
    if a.startswith("--tol-post="):
        TOL_POST = float(a.split("=", 1)[1])
BOXES = dict(a.split("=", 1) for a in sys.argv[1:] if not a.startswith("--"))
CACHE = os.path.join(os.path.dirname(fig("cutouts/x")), "annotated_states")
os.makedirs(CACHE, exist_ok=True)
V = np.array(VOX, float)
LOW = ("low confidence", "lower confidence")
BORDER = ("borderline", "boundary")


def state(c, sid):
    p = os.path.join(CACHE, f"{sid}.json")
    if not os.path.exists(p):
        json.dump(c.state.get_state_json(int(sid)), open(p, "w"))
        time.sleep(3)
    return json.load(open(p))


def layer(s, name, kind=None):
    for L in s["layers"]:
        if L.get("name") == name and (kind is None or L.get("type") == kind):
            return L
    return None


def flags(desc):
    d = (desc or "").lower()
    return any(k in d for k in LOW), any(k in d for k in BORDER), "glia" in d


def main():
    c = cave_client()
    stamp = utc_stamp()
    now = datetime.datetime.now(datetime.timezone.utc)
    per_box, pts = {}, []
    for box, sid in BOXES.items():
        s = state(c, sid)
        b = layer(s, "box")["annotations"][0]
        lo = np.minimum(b["pointA"], b["pointB"]).astype(float)
        hi = np.maximum(b["pointA"], b["pointB"]).astype(float)
        pre = [(np.array(a["point"], float), a.get("description", "")) for a in layer(s, "pre")["annotations"]]
        gt = []
        for a in layer(s, "ground truth")["annotations"]:
            A, B = np.array(a["pointA"], float), np.array(a["pointB"], float)
            k = int(np.argmin([np.linalg.norm((A - p) * V) for p, _ in pre])) if pre else -1
            lo_c, bo, gl = flags(a.get("description"))
            plo, pbo, _ = flags(pre[k][1]) if k >= 0 else (False, False, False)
            gt.append(dict(A=A, B=B, tbar=k, low=lo_c or plo, border=bo or pbo, glia=gl,
                           desc=a.get("description", "")))
        seg = layer(s, "R7 in the box", "segmentation") or next(
            (L for L in s["layers"] if L.get("type") == "segmentation" and L.get("segments")), None)
        target = [int(str(x).lstrip("!")) for x in (seg or {}).get("segments", [])]
        per_box[box] = dict(sid=sid, lo=lo, hi=hi, pre=pre, gt=gt, target=target)
        for g in gt:
            pts += [g["A"], g["B"]]
        pts += [p for p, _ in pre]
    # the boxes' target ids were saved when the boxes were drawn: follow edited ones to their current roots
    t = throttle(0, gap=3.0)
    tids = sorted({x for B in per_box.values() for x in B["target"]})
    if tids:
        cur = dict(zip(tids, c.chunkedgraph.is_latest_roots(tids)))
        for x in tids:
            if not cur[x]:
                t = throttle(t, gap=15.0)
                now_ids = [int(v) for v in c.chunkedgraph.get_latest_roots(x)]
                print(f"target {x} was edited, now {now_ids}")
                for B in per_box.values():
                    if x in B["target"]:
                        B["target"] = [v for v in B["target"] if v != x] + now_ids
    # roots now under every manual point (supervoxels cached; one get_roots call)
    keys = [",".join(f"{v:g}" for v in np.round(p, 1)) for p in pts]
    sv = supervoxels_at_xyz([[float(v) for v in k.split(",")] for k in keys])
    ok = [i for i, v in enumerate(sv) if v]
    t = throttle(t, gap=3.0)
    rr = np.asarray(c.chunkedgraph.get_roots([sv[i] for i in ok], timestamp=now)).astype(np.int64)
    root = {keys[i]: int(r) for i, r in zip(ok, rr)}
    rk = lambda p: root.get(",".join(f"{v:g}" for v in np.round(p, 1)), 0)

    rows, pairs = [], []
    for box, B in per_box.items():
        lo_nm, hi_nm = B["lo"] * V, B["hi"] * V
        t = throttle(t, gap=3.0)
        q = c.materialize.live_query("synapses_v2", timestamp=now, filter_spatial_dict={
            "ctr_pt_position": [(lo_nm - MARGIN_NM).tolist(), (hi_nm + MARGIN_NM).tolist()]})
        q = q[q.pre_pt_root_id != q.post_pt_root_id].reset_index(drop=True)
        P = pd.DataFrame({"pre_root": q.pre_pt_root_id.astype(np.int64), "post_root": q.post_pt_root_id.astype(np.int64)})
        for k in ("pre", "post", "ctr"):
            P[k] = list(np.stack(q[f"{k}_pt_position"].to_numpy()).astype(float))  # nm (live_query)
        P["inside"] = [bool(np.all(x >= lo_nm) and np.all(x <= hi_nm)) for x in P.ctr]
        G = pd.DataFrame(B["gt"])
        G["pre_root"] = [rk(a) or (rk(B["pre"][k][0]) if k >= 0 else 0) for a, k in zip(G.A, G.tbar)]
        G["post_root"] = [rk(b) for b in G.B]
        # candidate pairs
        cand = []
        for gi, g in G.iterrows():
            a_nm, b_nm = g.A * V, g.B * V
            for pi, p in P.iterrows():
                dpre, dpost = np.linalg.norm(p.pre - a_nm), np.linalg.norm(p.post - b_nm)
                if dpre > TOL_PRE:
                    continue
                if g.pre_root and p.pre_root != g.pre_root:
                    continue
                if g.post_root:
                    if p.post_root != g.post_root:
                        continue
                elif dpost > TOL_POST:
                    continue
                cand.append((dpre + dpost, gi, pi))
        G["match"], P["match"] = -1, -1
        for _, gi, pi in sorted(cand):
            if G.at[gi, "match"] < 0 and P.at[pi, "match"] < 0:
                G.at[gi, "match"], P.at[pi, "match"] = pi, gi
        T = set(B["target"])
        Pin = P[P.inside]

        def rec(m):
            return f"{(G[m].match >= 0).sum()}/{m.sum()}" if m.sum() else "0/0"

        sure = ~G.low & ~G.border
        tb = G.groupby("tbar").match.apply(lambda x: (x >= 0).any())
        row = dict(box=box, state=B["sid"], target=";".join(map(str, sorted(T))),
                   manual=len(G), manual_tbars=len(B["pre"]), low_conf=int(G.low.sum()), borderline=int(G.border.sum()),
                   predicted_in_box=len(Pin), matched=int((G.match >= 0).sum()),
                   recall=round((G.match >= 0).mean(), 3) if len(G) else np.nan,
                   recall_sure=round((G[sure].match >= 0).mean(), 3) if sure.any() else np.nan,
                   precision=round((Pin.match >= 0).mean(), 3) if len(Pin) else np.nan,
                   tbars_found=f"{int(tb.sum())}/{len(B['pre'])}",
                   target_manual=int(G.pre_root.isin(T).sum()), target_predicted=int(Pin.pre_root.isin(T).sum()),
                   target_recall=rec(G.pre_root.isin(T)),
                   manual_no_segment=int(((G.pre_root == 0) | (G.post_root == 0)).sum()))
        rows.append(row)
        for gi, g in G.iterrows():
            p = P.loc[g.match] if g.match >= 0 else None
            pairs.append(dict(box=box, kind="manual", i=gi, tbar=g.tbar, pre_root=g.pre_root, post_root=g.post_root,
                              low_conf=g.low, borderline=g.border, glia=g.glia, desc=g.desc, matched=g.match >= 0,
                              d_pre_nm=round(float(np.linalg.norm(p.pre - g.A * V)), 0) if p is not None else "",
                              d_post_nm=round(float(np.linalg.norm(p.post - g.B * V)), 0) if p is not None else "",
                              a_vox=", ".join(f"{v:.0f}" for v in g.A), b_vox=", ".join(f"{v:.0f}" for v in g.B)))
        for pi, p in Pin.iterrows():
            pairs.append(dict(box=box, kind="predicted", i=pi, pre_root=p.pre_root, post_root=p.post_root,
                              matched=p.match >= 0, a_vox=", ".join(f"{v:.0f}" for v in p.pre / V),
                              b_vox=", ".join(f"{v:.0f}" for v in p.post / V)))
        # review link spec (Okabe-Ito; plain layer names)
        ctr = ((B["lo"] + B["hi"]) / 2).tolist()
        spec = {"layout": "xy-3d", "position": ctr, "image": True, "cross_scale": 0.5, "scale": 1500, "compact": True,
                "neurons": [{"name": "target cell", "color": "#56B4E9", "ids": sorted(T)}] if T else [],
                "annotations": [
                    {"name": "box", "color": "#FFFFFF", "boxes": [[B["lo"].tolist(), B["hi"].tolist()]], "width": 4},
                    {"name": "manual synapses the prediction also found", "color": "#0072B2", "width": 3,
                     "lines": [[g.A.tolist(), g.B.tolist()] for _, g in G[G.match >= 0].iterrows()]},
                    {"name": "manual synapses the prediction missed", "color": "#E69F00", "width": 3,
                     "lines": [[g.A.tolist(), g.B.tolist()] for _, g in G[G.match < 0].iterrows()]},
                    {"name": "predictions with no manual synapse", "color": "#CC79A7", "width": 3,
                     "lines": [[(p.pre / V).tolist(), (p.post / V).tolist()] for _, p in Pin[Pin.match < 0].iterrows()]},
                    {"name": "predictions matching a manual synapse", "color": "#F0E442", "width": 2, "visible": False,
                     "lines": [[(p.pre / V).tolist(), (p.post / V).tolist()] for _, p in Pin[Pin.match >= 0].iterrows()]},
                ]}
        json.dump(spec, open(fig(f"cutouts/{stamp}_annotation_review_{box}_spec.json"), "w"))
        print(f"{box}: manual {len(G)} ({len(B['pre'])} T-bars), predicted in box {len(Pin)}, matched "
              f"{row['matched']}; recall {row['recall']}, precision {row['precision']}; target cell "
              f"{row['target_recall']} manual found, {row['target_predicted']} predicted", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(fig(f"cutouts/{stamp}_annotation_compare.tsv"), sep="\t", index=False)
    pd.DataFrame(pairs).to_csv(fig(f"cutouts/{stamp}_annotation_compare_pairs.tsv"), sep="\t", index=False)
    print(R.to_string(index=False))
    print(f"tolerances: presynaptic {TOL_PRE:g} nm, postsynaptic (only where a manual end has no segment) "
          f"{TOL_POST:g} nm; written figures/cutouts/{stamp}_annotation_compare*.tsv + review specs")


if __name__ == "__main__":
    main()
