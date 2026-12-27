"""Aedes cells that look like the fly's T2 / T2a / T3 (David 2026-12-08: "Are there cell types in FAAB that resemble
Drosophila T2 or T3 cells? Maybe inputs to T4/T5 but 1 hop down ... look at connectivity in the medulla?").

Fly reference (optic-lobe:v1.1, fly_type_profile.py): T2 822 / T2a 939 / T3 976 cells, about one of each per column.
All three: 83-86% of inputs in the medulla, ~70% of outputs in the lobula (layers 2-3), the rest in the medulla, none
in the lobula plate, and almost no synapses with T4 / T5 (< 0.1% of outputs). T3 has every medulla site in the
proximal layers M8-M10 and takes 22% of its input from Mi1 and 17% from Tm1; T2a is mostly proximal (M8-M10 ~85%,
a little M3), Mi1 17%, Tm1 14%; T2 has a distal (M1-M2) and a proximal (M8-M9) arbor, Tm2 12%, L5 8%, Tm3 7%,
Mi1 4%. Mi1 sends 4.6% of its output to T3 and 4.3% to T2a (as much as to one T4 subtype). Cell bodies of the T
cells lie proximal to the medulla (with the T4 / T5 cell bodies); Tm / Mi cell bodies lie distal to it.

Network-free: the per-cell neuropil scan (scratch/t4t5/ol_roi_scan.py) + the synapse snapshot's static positions +
the motion run's frames and shape clusters (run folder, carried to the scan's checkpoint through synapse ids) + an
optional nuclei table with current roots (NUCLEI.tsv: columns root, x_um, y_um, z_um).
Pool = right-side cells, not T4/T5 candidates, inputs mostly in the medulla, outputs mostly in the lobula, nothing in
the lobula plate or lamina, staying in the optic lobe. Per cell: depth of its medulla sites (AxisFrame, 0 distal,
1 proximal), depth of its lobula outputs (LayerFrame, T5 dendrite layer ~0.17), share of inputs from the Mi1-like
cells (c01 + c09) and from the main T5-input cluster (c02), synapses with T4 / T5, soma side when it has a nucleus
(nucleus nearer the lobula plate mesh = T side, nearer the lamina mesh = Tm side; corrected 2026-12-27, see main).
Writes figures/motion/<run>/t2t3_search_v2.tsv (wider pool since 2026-12-27; 'narrow' = in the old pool). Usage: python -u t2t3_search.py RUN SCAN.parquet [NUCLEI.tsv]"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import VOX, run_dir  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402

LABS = list(ol_meshes.FINE)
PROX = 0.6   # medulla depth from which a site counts as proximal (fly M8-M10 start at ~0.65)


def carry(run, S):
    """the run's cells (roots of its checkpoint) -> roots at the scan's checkpoint, by the synapse ids they share"""
    old = pd.read_parquet(os.path.join(run_dir(run), "syn.parquet"), columns=["id", "pre", "post"])
    m = old.merge(S[["id", "pre_root", "post_root"]], on="id", how="inner")
    a = pd.concat([m[["pre", "pre_root"]].set_axis(["old", "new"], axis=1), m[["post", "post_root"]].set_axis(["old", "new"], axis=1)])
    t = a.groupby(["old", "new"]).size().rename("w").reset_index().sort_values("w", ascending=False)
    n = a.groupby("old").size()
    top = t.drop_duplicates("old")
    top = top[top.w >= 0.5 * top.old.map(n)]
    return dict(zip(top.old, top.new))


def main():
    run, scan = sys.argv[1], sys.argv[2]
    d = run_dir(run)
    R = pd.read_parquet(scan).set_index("root")
    tag = R.checkpoint.iloc[0]
    S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
    fine_out = R[[f"out_{L}" for L in LABS]].sum(axis=1)
    fine_in = R[[f"in_{L}" for L in LABS]].sum(axis=1)
    R["out_outside"] = (R.n_out - fine_out) / R.n_out.clip(lower=1)
    R["in_outside"] = (R.n_in - fine_in) / R.n_in.clip(lower=1)
    ni, no = R.n_in.clip(lower=1), R.n_out.clip(lower=1)
    # 2026-12-27: a wider pool (was >= 120 inputs, >= 30 outputs, >= 50% of inputs in the medulla, >= 35% of outputs
    # in the lobula): a cell-body-first count found 112 T-side medulla -> lobula cells the narrow pool or the arbor
    # rule had left out. The column 'narrow' marks the cells of the old pool.
    pool = R[(R.n_in.between(60, 4000)) & (R.out_LO_R >= 15) & ~R.t4t5_R
             & (R.in_ME_R / ni >= 0.4) & (R.out_LO_R / no >= 0.2)
             & (R.out_LOP_R / no < 0.05) & (R.in_LOP_R / ni < 0.05) & (R.out_LA_R / no < 0.03) & (R.in_LA_R / ni < 0.03)
             & (R.out_outside < 0.2) & (R.in_outside < 0.2)].copy()
    pool["narrow"] = (pool.n_in >= 120) & (pool.n_out >= 30) & (pool.in_ME_R / pool.n_in >= 0.5) & (pool.out_LO_R / pool.n_out.clip(lower=1) >= 0.35)
    print(f"checkpoint {tag}: right-side cells with medulla inputs and lobula outputs, no lobula plate / lamina, staying in "
          f"the optic lobe: {len(pool):,} (of {int((R.in_ME_R >= 60).sum()):,} cells with >= 60 medulla inputs)")
    new = carry(run, S)
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
    K["new"] = K.cell.map(new)
    clu = dict(zip(K.new.dropna().astype("int64"), K.cluster[K.new.notna()]))
    print(f"shape clusters carried to {tag}: {len(clu):,} of {len(K):,} cells")
    mi1 = {r for r, c in clu.items() if c in ("c01", "c09")}
    c02 = {r for r, c in clu.items() if c == "c02"}
    t45 = set(R.index[R.t4t5_R])
    pset = set(pool.index)
    I = S[S.post_root.isin(pset)]
    O = S[S.pre_root.isin(pset)]
    gi = I.groupby("post_root")
    pool["in_mi1"] = gi.pre_root.apply(lambda v: v.isin(mi1).sum()).reindex(pool.index).fillna(0) / pool.n_in
    pool["in_c02"] = gi.pre_root.apply(lambda v: v.isin(c02).sum()).reindex(pool.index).fillna(0) / pool.n_in
    pool["n_mi1_cells"] = I[I.pre_root.isin(mi1)].groupby("post_root").pre_root.nunique().reindex(pool.index).fillna(0).astype(int)
    pool["in_t45"] = gi.pre_root.apply(lambda v: v.isin(t45).sum()).reindex(pool.index).fillna(0) / pool.n_in
    pool["out_t45"] = O.groupby("pre_root").post_root.apply(lambda v: v.isin(t45).sum()).reindex(pool.index).fillna(0) / pool.n_out
    pool["cluster"] = [clu.get(r, "") for r in pool.index]
    # depths
    fr = FT.load_aedes(run)
    snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
    me, lo = LABS.index("ME_R"), LABS.index("LO_R")
    rows = []
    for name, T, key in (("in", I, "post_root"), ("out", O, "pre_root")):
        T = T[T.roi.isin([me, lo])]
        P = snap.static(T.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[T.id.to_numpy()]
        P = P[["pre_x", "pre_y", "pre_z"]].to_numpy(float) * VOX
        dep = np.full(len(T), np.nan)
        mm = (T.roi == me).to_numpy()
        dep[mm] = fr["faces"]["ME"].depth(P[mm])[0]
        dep[~mm] = fr["lo"].depth01(P[~mm])
        rows.append(pd.DataFrame({"cell": T[key].to_numpy(), "kind": name, "me": mm, "depth": dep}))
        print(f"  {name}: {len(T):,} sites placed", flush=True)
    Z = pd.concat(rows)
    zm = Z[Z.me]
    g = zm.groupby("cell").depth
    pool["me_sites"] = g.size().reindex(pool.index).fillna(0).astype(int)
    pool["me_d05"] = g.quantile(0.05).reindex(pool.index)
    pool["me_d50"] = g.median().reindex(pool.index)
    pool["me_prox"] = zm.assign(p=zm.depth >= PROX).groupby("cell").p.mean().reindex(pool.index)
    pool["me_distal"] = zm.assign(p=zm.depth < 0.35).groupby("cell").p.mean().reindex(pool.index)
    pool["lo_out_depth"] = Z[~Z.me & (Z.kind == "out")].groupby("cell").depth.median().reindex(pool.index)
    pool["kind"] = np.where(pool.me_prox >= 0.9, "proximal only (T3-like)",
                            np.where(pool.me_prox >= 0.7, "mostly proximal (T2a-like)",
                                     np.where((pool.me_distal >= 0.15) & (pool.me_prox >= 0.3), "distal + proximal (T2- or Tm-like)",
                                              "other (Tm-like)")))
    # soma side from the nuclei table
    pool["soma_depth"] = np.nan
    ref = {}
    if len(sys.argv) > 3:
        N = pd.read_csv(sys.argv[3], sep="\t").drop_duplicates("root", keep=False).set_index("root")
        N["soma_depth"] = fr["faces"]["ME"].depth(N[["x_um", "y_um", "z_um"]].to_numpy(float))[0]
        pool["soma_depth"] = N.soma_depth.reindex(pool.index)
        ref = {"T4/T5 candidates": N.soma_depth.reindex(list(t45)).dropna(),
               "Mi1-like (c01 + c09)": N.soma_depth.reindex(list(mi1)).dropna(),
               "main T5 inputs (c02)": N.soma_depth.reindex(list(c02)).dropna()}
        for k, v in ref.items():
            print(f"  soma depth along the medulla column axis, {k}: {len(v)} with a nucleus, median {v.median():.2f} "
                  f"(10-90%: {v.quantile(.1):.2f} to {v.quantile(.9):.2f}); distal side (< 0.3) {100 * (v < 0.3).mean():.0f}%, "
                  f"proximal side (> 0.7) {100 * (v > 0.7).mean():.0f}%")
    # CELL BODY SIDE, corrected 2026-12-27: the nucleus is nearer the lobula plate mesh (T cells) or the lamina mesh
    # (Tm / Mi cells). Fly check (tmp/fly_soma_side2.py): T2 / T2a / T3 nearer the lobula plate 2,728 of 2,728; Tm /
    # Mi nearer the lamina 88%. The depth along the medulla columns (soma_depth, kept for reference) was WRONG for
    # cell bodies beside the medulla's edge: nuclei 3-30 um from the lamina got 0.75-1.3 = 'proximal', and 17 of 22
    # 'T2-like' cells turned out to be Tm-side (Yerbol Kurmangaliyev, via David: "nearly all T2-like and T2a-like
    # are actually most likely to be Tm cells").
    pool["um_LA"], pool["um_LOP"] = np.nan, np.nan
    if len(sys.argv) > 3:
        from scipy.spatial import cKDTree
        Pn = N[["x_um", "y_um", "z_um"]].to_numpy(float)
        for k in ("LA", "LOP"):
            N[f"um_{k}"] = cKDTree(ol_meshes.mesh(f"{k}_R")[0] / 1000.0).query(Pn)[0]
            pool[f"um_{k}"] = N[f"um_{k}"].reindex(pool.index)
    pool["soma"] = np.where(pool.um_LA.isna(), "no nucleus", np.where(pool.um_LOP < pool.um_LA, "proximal side (T-like)", "distal side (Tm-like)"))
    pd.set_option("display.width", 250)
    print("\npool by medulla arbor x soma side:")
    print(pd.crosstab(pool.kind, pool.soma).to_string())
    cols = ["n_in", "n_out", "in_mi1", "n_mi1_cells", "in_c02", "in_t45", "out_t45", "me_d05", "me_d50", "me_prox", "lo_out_depth"]
    print("\nmedians by medulla arbor:")
    print(pool.groupby("kind")[cols].median().round(3).assign(cells=pool.groupby("kind").size()).to_string())
    print("\nmedians by soma side (cells with a nucleus):")
    print(pool[pool.soma != "no nucleus"].groupby("soma")[cols].median().round(3).assign(cells=pool[pool.soma != "no nucleus"].groupby("soma").size()).to_string())
    print("\nshape cluster of the pool cells (2026-12-07 run; blank = not a T4/T5 input candidate):")
    print(pd.crosstab(pool.kind, pool.cluster.replace("", "(none)")).to_string())
    # Mi1-like cells: where their output goes at this checkpoint
    om = S[S.pre_root.isin(mi1)]
    tot = R.n_out.reindex(list(mi1)).sum()
    kind_of = pool.kind.to_dict()
    tgt = om.post_root.map(lambda r: "T4/T5 candidates" if r in t45 else kind_of.get(r, clu.get(r, "other")))
    print(f"\nMi1-like cells ({len(mi1)}): {tot:,.0f} outputs; share by target: "
          + ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in tgt.value_counts().head(12).items()))
    out = os.path.join(d, "t2t3_search_v2.tsv")  # t2t3_search.tsv = the 2026-12-08 run (narrow pool, old cell body side)
    pool.reset_index().to_csv(out, sep="\t", index=False)
    print(f"written {out}")
    for k in ("proximal only (T3-like)", "mostly proximal (T2a-like)"):
        q = pool[(pool.kind == k)].sort_values("in_mi1", ascending=False)
        print(f"\n{k}: top by Mi1-like input share")
        print(q.head(12)[["n_in", "n_out", "in_mi1", "n_mi1_cells", "in_c02", "out_t45", "me_d05", "me_prox", "lo_out_depth", "soma", "cluster"]].round(2).to_string())


if __name__ == "__main__":
    main()
