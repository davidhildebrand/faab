"""Gather the fly reference for the motion-circuit analyses (#1 column map, #4 receptive fields, #5 hop-2 typing;
David 2026-12-06) from neuPrint optic-lobe:v1.1 (Janelia; one male optic lobe, right side; not CAVE). Serial queries,
cached per step in figures/motion/fly/; a rerun skips what exists. Positions in um (neuPrint voxels are 8 nm).

Steps:
  candidates  every cell with >= MIN_W synapses onto the T4a-d / T5a-d population (one query per target type), with
              its type: the fly counterpart of the Aedes cells to type. A sample is drawn: up to N_TYPE cells per type
              (seed 0), every type with >= MIN_TYPE cells; plus the landmark types (L1-L5, C2, C3, T1, R7, R8).
              -> cand_all.tsv, cells.tsv (id, type, set, n_t45)
  sites       every synaptic site (pre and post) of the sampled cells: x, y, z, kind, region (ME/LO/LOP/LA/'')
              -> sites.parquet
  partners    per sampled cell the summed synapse weight to / from every partner type -> partners.parquet
  partners_roi  the same, split by the neuropil the synapses lie in (the connection's roiInfo), so that shares can
              be taken within a neuropil and survive truncation -> partners_roi.parquet (cell, dir, ptype, reg, w)
  meshes      the ME(R), LO(R), LOP(R), LA(R) ROI meshes -> mesh_<name>.npz (v um, f)
  columns     the column test set for #1: every Mi1 (the anchors) and every cell of TEST_TYPES with its assigned hex
              column (assignedOlHex1/2) and its presynaptic sites in ME -> col_cells.tsv, col_sites.parquet
  t45         the 480 sampled T4/T5 of the 2026-11-24 fly check (figures/t4t5/*_fly_t4t5_raw.pkl) as sites and as
              synapse-level inputs with the input cell's type and its position s along the dendrite's branch axis
              -> t45_cells.tsv, t45_in.parquet (pre, post, pre_type, x, y, z, s)
  hex         the published column (assignedOlHex1/2) of every input cell of the sampled T4/T5 that has one
              -> t45_input_hex.tsv (id, type, hex1, hex2), for the receptive-field test (#4)
Usage: fly_gather.py candidates | sites | partners | partners_roi | meshes | columns | t45 | hex | all"""
import glob
import io
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
from faab.config import fig  # noqa: E402

OUT = run_dir("fly")
NM = 0.008  # um per neuPrint voxel
T45 = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"]
LANDMARK = ["L1", "L2", "L3", "L4", "L5", "C2", "C3", "T1", "R7y", "R7p", "R8y", "R8p"]
TEST_TYPES = ["L1", "L2", "Mi4", "Mi9", "Tm1", "Tm2", "Tm9", "C3", "Tm20"]
MIN_W, N_TYPE, MIN_TYPE = 30, 30, 8
PAUSE = 0.5
ROI = {"ME(R)": "ME", "LO(R)": "LO", "LOP(R)": "LOP", "LA(R)": "LA"}


def nc():
    from faab.clients.neuprint import OPTIC_LOBE, client
    return client(OPTIC_LOBE)


def q(c, cy):
    time.sleep(PAUSE)
    return c.fetch_custom(cy)


def cmd_candidates():
    p = os.path.join(OUT, "cells.tsv")
    if os.path.exists(p):
        return print("cells.tsv exists")
    c = nc()
    parts = []
    for t in T45:
        d = q(c, f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE b.type = '{t}' "
                 "RETURN a.bodyId AS id, a.type AS type, sum(e.weight) AS w")
        parts.append(d.assign(target=t))
        print(f"  inputs of {t}: {len(d)} cells", flush=True)
    A = pd.concat(parts)
    W = A.groupby(["id", "type"], dropna=False).w.sum().reset_index().rename(columns={"w": "n_t45"})
    W["n_t4"] = W.id.map(A[A.target.str.startswith("T4")].groupby("id").w.sum()).fillna(0).astype(int)
    W["n_t5"] = W.id.map(A[A.target.str.startswith("T5")].groupby("id").w.sum()).fillna(0).astype(int)
    W["type"] = W.type.fillna("")
    W.to_csv(os.path.join(OUT, "cand_all.tsv"), sep="\t", index=False)
    C = W[(W.n_t45 >= MIN_W) & ~W.type.isin(T45)]
    vc = C[C.type != ""].type.value_counts()
    print(f"cells with >= {MIN_W} synapses onto T4/T5 (not T4/T5 themselves): {len(C)}; types with >= {MIN_TYPE} cells: "
          f"{(vc >= MIN_TYPE).sum()}; untyped: {(C.type == '').sum()}")
    rng = np.random.default_rng(0)
    pick = []
    for t, n in vc.items():
        ids = C[C.type == t].id.to_numpy()
        if n >= MIN_TYPE:
            pick += [(i, t, "cand") for i in rng.choice(ids, min(N_TYPE, n), replace=False)]
        else:
            pick += [(i, t, "cand") for i in ids[:3]]  # rare types: a few, they become 'other'
    have = {i for i, _, _ in pick}
    L = q(c, f"MATCH (n:Neuron) WHERE n.type IN {LANDMARK} RETURN n.bodyId AS id, n.type AS type")
    for t, g in L.groupby("type"):
        ids = g.id.to_numpy()
        for i in rng.choice(ids, min(N_TYPE, len(ids)), replace=False):
            if i not in have:
                pick.append((i, t, "landmark"))
                have.add(i)
    S = pd.DataFrame(pick, columns=["id", "type", "set"])
    S["n_t45"] = S.id.map(W.set_index("id").n_t45).fillna(0).astype(int)
    S["n_t4"] = S.id.map(W.set_index("id").n_t4).fillna(0).astype(int)
    S["n_t5"] = S.id.map(W.set_index("id").n_t5).fillna(0).astype(int)
    S.to_csv(p, sep="\t", index=False)
    print(f"sampled {len(S)} cells of {S.type.nunique()} types -> {p}")
    print(vc.head(45).to_string())


def cmd_sites():
    p = os.path.join(OUT, "sites.parquet")
    if os.path.exists(p):
        return print("sites.parquet exists")
    from neuprint import NeuronCriteria as NC, fetch_synapses
    c = nc()
    C = pd.read_csv(os.path.join(OUT, "cells.tsv"), sep="\t")
    ids, parts = C.id.tolist(), []
    t0 = time.time()
    for b in range(0, len(ids), 20):
        time.sleep(PAUSE)
        d = fetch_synapses(NC(bodyId=ids[b:b + 20]), client=c)
        parts.append(pd.DataFrame({"cell": d.bodyId.to_numpy(), "kind": d.type.to_numpy(),
                                   "x": d.x.to_numpy() * NM, "y": d.y.to_numpy() * NM, "z": d.z.to_numpy() * NM,
                                   "reg": d.roi.map(ROI).fillna("").to_numpy()}))
        if (b // 20) % 10 == 9:
            print(f"  {b + 20}/{len(ids)} cells, {sum(len(x) for x in parts)} sites, {time.time() - t0:.0f} s", flush=True)
    S = pd.concat(parts)
    S.to_parquet(p, index=False)
    print(f"{len(S)} sites of {S.cell.nunique()} cells -> {p}")


def cmd_partners():
    p = os.path.join(OUT, "partners.parquet")
    if os.path.exists(p):
        return print("partners.parquet exists")
    c = nc()
    C = pd.read_csv(os.path.join(OUT, "cells.tsv"), sep="\t")
    ids, parts = C.id.tolist(), []
    for b in range(0, len(ids), 150):
        part = ids[b:b + 150]
        o = q(c, f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE a.bodyId IN {part} "
                 "RETURN a.bodyId AS cell, b.type AS ptype, sum(e.weight) AS w")
        i = q(c, f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE b.bodyId IN {part} "
                 "RETURN b.bodyId AS cell, a.type AS ptype, sum(e.weight) AS w")
        parts += [o.assign(dir="out"), i.assign(dir="in")]
        print(f"  {b + len(part)}/{len(ids)}", flush=True)
    P = pd.concat(parts)
    P["ptype"] = P.ptype.fillna("")
    P.to_parquet(p, index=False)
    print(f"{len(P)} (cell, direction, partner type) rows -> {p}")


def cmd_partners_roi():
    import json
    p = os.path.join(OUT, "partners_roi.parquet")
    if os.path.exists(p):
        return print("partners_roi.parquet exists")
    c = nc()
    C = pd.read_csv(os.path.join(OUT, "cells.tsv"), sep="\t")
    ids, parts = C.id.tolist(), []
    for b in range(0, len(ids), 100):
        part = ids[b:b + 100]
        for direction, cy in (("out", f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE a.bodyId IN {part} "
                                      "RETURN a.bodyId AS cell, b.type AS ptype, e.weight AS w, e.roiInfo AS roi"),
                              ("in", f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE b.bodyId IN {part} "
                                     "RETURN b.bodyId AS cell, a.type AS ptype, e.weight AS w, e.roiInfo AS roi")):
            d = q(c, cy)
            rows = []
            for cell, ptype, w, roi in zip(d.cell, d.ptype.fillna(""), d.w, d.roi):
                info = json.loads(roi) if isinstance(roi, str) else (roi or {})
                used = 0
                for name, reg in ROI.items():
                    k = int((info.get(name) or {}).get("post", 0))
                    if k:
                        rows.append((cell, ptype, reg, k))
                        used += k
                if w - used > 0:
                    rows.append((cell, ptype, "", int(w - used)))
            g = pd.DataFrame(rows, columns=["cell", "ptype", "reg", "w"]).groupby(["cell", "ptype", "reg"]).w.sum()
            parts.append(g.reset_index().assign(dir=direction))
        print(f"  {b + len(part)}/{len(ids)}", flush=True)
    P = pd.concat(parts)
    P.to_parquet(p, index=False)
    print(f"{len(P)} (cell, direction, partner type, neuropil) rows -> {p}")


def cmd_meshes():
    import trimesh
    c = nc()
    for roi, name in ROI.items():
        p = os.path.join(OUT, f"mesh_{name}.npz")
        if os.path.exists(p):
            continue
        time.sleep(PAUSE)
        b = c.fetch_roi_mesh(roi)
        m = trimesh.load(io.BytesIO(b), file_type="obj", process=False)
        np.savez_compressed(p, v=np.asarray(m.vertices, float) * NM, f=np.asarray(m.faces))
        print(f"  {roi}: {len(m.vertices)} vertices, extent um {np.ptp(np.asarray(m.vertices) * NM, axis=0).round(0)}")


def cmd_columns():
    p = os.path.join(OUT, "col_sites.parquet")
    if os.path.exists(p):
        return print("col_sites.parquet exists")
    from neuprint import NeuronCriteria as NC, SynapseCriteria as SC, fetch_synapses
    c = nc()
    types = ["Mi1"] + TEST_TYPES
    C = q(c, f"MATCH (n:Neuron) WHERE n.type IN {types} RETURN n.bodyId AS id, n.type AS type, "
             "n.assignedOlHex1 AS hex1, n.assignedOlHex2 AS hex2")
    C.to_csv(os.path.join(OUT, "col_cells.tsv"), sep="\t", index=False)
    print(C.type.value_counts().to_dict(), flush=True)
    ids, parts, t0 = C.id.tolist(), [], time.time()
    for b in range(0, len(ids), 40):
        time.sleep(PAUSE)
        d = fetch_synapses(NC(bodyId=ids[b:b + 40]), SC(rois=["ME(R)"], type="pre", primary_only=True), client=c)
        parts.append(pd.DataFrame({"cell": d.bodyId.to_numpy(), "x": d.x.to_numpy() * NM, "y": d.y.to_numpy() * NM,
                                   "z": d.z.to_numpy() * NM}))
        if (b // 40) % 20 == 19:
            print(f"  {b + 40}/{len(ids)} cells, {sum(len(x) for x in parts)} sites, {time.time() - t0:.0f} s", flush=True)
    S = pd.concat(parts)
    S.to_parquet(p, index=False)
    print(f"{len(S)} presynaptic ME sites of {S.cell.nunique()} cells -> {p}")


def cmd_t45():
    p = os.path.join(OUT, "t45_in.parquet")
    if os.path.exists(p):
        return print("t45_in.parquet exists")
    raw = pickle.load(open(sorted(glob.glob(os.path.join(fig("t4t5"), "*_fly_t4t5_raw.pkl")))[-1], "rb"))
    cells = pd.DataFrame(raw["cells"]) if not isinstance(raw["cells"], pd.DataFrame) else raw["cells"]
    print("raw cells:", list(cells.columns) if hasattr(cells, "columns") else type(cells), len(cells))
    types = pd.read_csv(os.path.join(fig("t4t5"), "fly_input_types.tsv"), sep="\t")
    tmap = dict(zip(types.id, types.type.fillna("")))
    D = pd.read_csv(os.path.join(fig("t4t5"), "fly_direction_measures.tsv"), sep="\t")
    ctype = dict(zip(D.cell, D.type))
    inp = raw["inp"]
    T = pd.DataFrame({"pre": inp.bodyId_pre.to_numpy(), "post": inp.bodyId_post.to_numpy(),
                      "x": inp.x_post.to_numpy() * NM, "y": inp.y_post.to_numpy() * NM, "z": inp.z_post.to_numpy() * NM,
                      "reg": inp.roi_post.map(ROI).fillna("").to_numpy()})
    T["pre_type"] = T.pre.map(tmap).fillna("")
    T["post_type"] = T.post.map(ctype).fillna("")
    out = raw["out"]
    O = pd.DataFrame({"pre": out.bodyId_pre.to_numpy(), "post": out.bodyId_post.to_numpy(),
                      "x": out.x_pre.to_numpy() * NM, "y": out.y_pre.to_numpy() * NM, "z": out.z_pre.to_numpy() * NM,
                      "reg": out.roi_pre.map(ROI).fillna("").to_numpy()})
    O["pre_type"] = O.pre.map(ctype).fillna("")
    T.to_parquet(p, index=False)
    O.to_parquet(os.path.join(OUT, "t45_out.parquet"), index=False)
    pd.DataFrame({"id": list(ctype), "type": list(ctype.values())}).to_csv(os.path.join(OUT, "t45_cells.tsv"), sep="\t",
                                                                           index=False)
    print(f"{len(T)} input and {len(O)} output synapses of {len(ctype)} sampled T4/T5 -> {p}")


def cmd_hex():
    p = os.path.join(OUT, "t45_input_hex.tsv")
    if os.path.exists(p):
        return print("t45_input_hex.tsv exists")
    c = nc()
    T = pd.read_parquet(os.path.join(OUT, "t45_in.parquet"), columns=["pre"])
    ids = sorted(set(int(i) for i in T.pre))
    parts = []
    for b in range(0, len(ids), 3000):
        parts.append(q(c, f"MATCH (n:Neuron) WHERE n.bodyId IN {ids[b:b + 3000]} AND n.assignedOlHex1 IS NOT NULL "
                          "RETURN n.bodyId AS id, n.type AS type, n.assignedOlHex1 AS hex1, n.assignedOlHex2 AS hex2"))
    H = pd.concat(parts)
    H.to_csv(p, sep="\t", index=False)
    print(f"{len(H)} of {len(ids)} input cells have a published column ({H.type.value_counts().head(12).to_dict()})")


if __name__ == "__main__":
    steps = dict(hex=cmd_hex, candidates=cmd_candidates, sites=cmd_sites, partners=cmd_partners, partners_roi=cmd_partners_roi,
                 meshes=cmd_meshes,
                 columns=cmd_columns, t45=cmd_t45)
    todo = list(steps) if sys.argv[1] == "all" else sys.argv[1:]
    for s_ in todo:
        print(f"== {s_}", flush=True)
        steps[s_]()
