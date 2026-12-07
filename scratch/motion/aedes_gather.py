"""Gather the Aedes data for the motion-circuit analyses (#1 column map, #4 receptive fields, #5 hop-2 typing; David
2026-12-06), network-free: the local synapse snapshot pinned to one checkpoint (no CAVE catch-up), the newest backup's
labeled cells, and the cached optic-lobe meshes. Right optic lobe.

Cells (cells.tsv: id, set, label, conf, group, status, n_t45):
  T4 / T5   the T4T5s tab (putative_type, confidence; confirmed_type wins)
  LMC       the LMCs tab, side R (putative_type L1-L5, confidence; confirmed_type wins)
  PR        the PRs tab, right-side groups (class, group)
  cand      every other cell with >= MIN_CAND synapses onto the T4/T5 cells at the checkpoint (the cells to type, #5)
A sheet id without synapses at the checkpoint (edited since) is left out and counted.
Synapses (syn.parquet): every synapse whose pre or post cell is in the sets: id, pre, post, the presynaptic site
(px, py, pz) and postsynaptic site (qx, qy, qz) in um, and reg = the right-side neuropil holding the presynaptic site
(LA / ME / LO / LOP, else '').
Writes figures/motion/<run>/cells.tsv, syn.parquet, meta.json. Usage: aedes_gather.py RUN BOOK.xlsx TAG"""
import collections
import json
import os
import sys
import time

import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, "/Users/davidh/Data/Vibe/FAAB/faab/scripts/bot")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faab_ol_bot as B  # noqa: E402  (scan: rows with their PR group)
from common import VOX, run_dir  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402

MIN_CAND = 10
LEFT_GROUPS_FROM = 103  # PR groups 103-134 are the left eye


def main():
    run, book, tag = sys.argv[1:4]
    out_dir = run_dir(run)
    t0 = time.time()
    rows = B.scan(openpyxl.load_workbook(book))
    cells = {}

    def add(i, **kw):
        if i.isdigit() and len(i) == 18 and i not in cells:
            cells[i] = dict(id=i, **kw)
    for x in rows:
        v = x["v"]
        i = v.get("root_id_curr", "")
        if x["tab"] == "T4T5s":
            lab = (v.get("confirmed_type", "") or v.get("putative_type", "")).strip()
            add(i, set=lab[:2] if lab[:2] in ("T4", "T5") else "T4T5?", label=lab,
                conf="confirmed" if v.get("confirmed_type", "").strip() else v.get("confidence", ""),
                group="", status=v.get("status", ""))
    for x in rows:
        v = x["v"]
        i = v.get("root_id_curr", "")
        if x["tab"] == "LMCs" and v.get("side", "") == "R":
            lab = (v.get("confirmed_type", "") or v.get("putative_type", "")).strip()
            add(i, set="LMC", label=lab, conf="confirmed" if v.get("confirmed_type", "").strip() else v.get("confidence", ""),
                group="", status=v.get("status", ""))
    for x in rows:
        v = x["v"]
        i = v.get("root_id_curr", "")
        if x["tab"] == "PRs" and x.get("group") is not None and x["group"] < LEFT_GROUPS_FROM:
            add(i, set="PR", label=v.get("class", ""), conf="", group=str(x["group"]), status=v.get("status", ""))
    print("sheet cells:", collections.Counter(c["set"] for c in cells.values()))
    snap = synsnap.Snapshot(auto_refresh=False)
    t45 = [int(i) for i, c in cells.items() if c["set"] in ("T4", "T5", "T4T5?")]
    inp = snap.synapses(post=t45, when=tag)
    n = inp[~inp.pre_root.isin(t45)].groupby("pre_root").size()
    n_all = inp.groupby("pre_root").size()
    cand = [str(i) for i in n[n >= MIN_CAND].index]
    n_new = 0
    for i in cand:
        if i not in cells:
            cells[i] = dict(id=i, set="cand", label="", conf="", group="", status="")
            n_new += 1
    for i, c in cells.items():
        c["n_t45"] = int(n_all.get(int(i), 0))
    print(f"candidates (>= {MIN_CAND} synapses onto T4/T5): {len(cand)}, of them not on a sheet set: {n_new}")
    ids = [int(i) for i in cells]
    o = snap.synapses(pre=ids, when=tag, positions=True)
    i_ = snap.synapses(post=ids, when=tag, positions=True)
    S = pd.concat([o, i_]).drop_duplicates("id")
    S = S[S.pre_root != S.post_root]
    present = set(S.pre_root.astype(str)) | set(S.post_root.astype(str))
    gone = [i for i in cells if i not in present]
    print(f"synapses of the sets at {tag}: {len(S)}; sheet ids without synapses there (edited since, or fragments "
          f"without any): {len(gone)} ({collections.Counter(cells[i]['set'] for i in gone)})")
    P = S[["pre_x", "pre_y", "pre_z"]].to_numpy(float) * VOX
    Q = S[["post_x", "post_y", "post_z"]].to_numpy(float) * VOX
    reg = np.array([""] * len(S), dtype=object)
    lab = ol_meshes.assign(P, ["LA_R", "ME_R", "LO_R", "LOP_R"])
    for L in ("LA_R", "ME_R", "LO_R", "LOP_R"):
        reg[lab == L] = L[:-2]
    D = pd.DataFrame({"id": S.id.to_numpy(), "pre": S.pre_root.to_numpy("int64"), "post": S.post_root.to_numpy("int64"),
                      "px": P[:, 0], "py": P[:, 1], "pz": P[:, 2], "qx": Q[:, 0], "qy": Q[:, 1], "qz": Q[:, 2],
                      "reg": reg})
    D.to_parquet(os.path.join(out_dir, "syn.parquet"), index=False)
    C = pd.DataFrame([c for i, c in cells.items() if i in present])
    C.to_csv(os.path.join(out_dir, "cells.tsv"), sep="\t", index=False)
    json.dump(dict(book=os.path.basename(book), tag=tag, min_cand=MIN_CAND, n_cells=len(C), n_syn=len(D),
                   species="aedes"), open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print(f"cells {C.set.value_counts().to_dict()}; synapses by neuropil {collections.Counter(reg).most_common()}")
    print(f"written {out_dir}/cells.tsv, syn.parquet in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
