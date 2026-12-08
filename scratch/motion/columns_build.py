"""Build and test the medulla column map (#1 of the motion-literature plan, David 2026-12-06) with faab.columns.
Network-free.

  fly          the test against the published grid (neuPrint optic-lobe:v1.1 assignedOlHex1/2; Nern 2025,
               10.1038/s41586-025-08746-0): paths of every Mi1, grown into a hex grid; (1) how many Mi1 get exactly
               their published column (after one integer change of axes); (2) cells of other columnar types (L1, L2,
               Mi4, Mi9, Tm1, Tm2, Tm9, C3, Tm20) are assigned to a column by their ME synapses - is it their published
               one; (3) the same with anchors removed at random and jittered, to mimic incomplete Aedes anchors
               -> figures/motion/fly/columns_fly.tsv (+ _knots.npy), columns_fly_test.tsv, columns_fly_robust.tsv
  aedes RUN    the same growth on the Aedes right medulla, anchors = the anchor type of aedes_cluster.py (the
               Mi1-like clusters). KEPT AS THE NEGATIVE RESULT (2026-12-07): the grid places only 343 of 674 anchors
               with 161 site conflicts and a wrong basis (7.2 / 6.3 um at 42 degrees), because the Aedes anchors do
               not sit on a lattice (Voronoi-area CV 0.34 against the fly Mi1's 0.14; nearest-neighbour regularity
               4.4 against 8.6). The Aedes map is the continuous chart of aedes_map.py instead; this branch still
               writes columns.tsv / column_cells.tsv for comparison and must not be used for column addresses
Usage: columns_build.py fly | aedes RUN"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402


def cell_columns(cmap, sites):
    """per cell: the column holding most of its sites, the share there, the share of its sites on the map, and its
    mean fractional coordinates"""
    col, pq, frac, dist = cmap.assign(sites[["x", "y", "z"]].to_numpy(float))
    T = pd.DataFrame({"cell": sites.cell.to_numpy(), "col": col, "pf": frac[:, 0], "qf": frac[:, 1]})
    rows = []
    for c, g in T.groupby("cell"):
        on = g[g.col >= 0]
        if not len(on):
            rows.append(dict(cell=c, col=-1, share=0.0, on_map=0.0, n=len(g), pf=np.nan, qf=np.nan))
            continue
        vc = on.col.value_counts()
        rows.append(dict(cell=c, col=int(vc.index[0]), share=float(vc.iloc[0] / len(on)), on_map=len(on) / len(g),
                         n=len(g), pf=float(on.pf.mean()), qf=float(on.qf.mean())))
    R = pd.DataFrame(rows)
    R["p"] = [cmap.pq[c][0] if c >= 0 else np.nan for c in R.col]
    R["q"] = [cmap.pq[c][1] if c >= 0 else np.nan for c in R.col]
    return R


def cmd_fly():
    d = run_dir("fly")
    C = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    S = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    F = FT.fly_faces()["ME"]
    typ = dict(zip(C.id, C.type))
    hx = C.set_index("id")[["hex1", "hex2"]]
    mi1 = S[S.cell.map(typ) == "Mi1"]
    pins, knots = CM.make_pins(mi1, F)
    print(f"Mi1 paths: {len(pins)} of {mi1.cell.nunique()} cells; sites / cell {pins.n.median():.0f}, lateral rms around "
          f"the path {pins.lat_rms.median():.2f} um")
    grid, Kg, info = CM.grow(pins, knots)
    G = grid[~grid.virtual]
    H = hx.loc[G.cell.astype(int)].to_numpy()
    M, t, exact = CM.integer_map(G[["p", "q"]].to_numpy(), H)
    print(f"(1) Mi1 on the grid: {len(G)} of {len(pins)}; published column recovered exactly for {exact:.1%} "
          f"(axes map {M.astype(int).tolist()}, offset {t.astype(int).tolist()}); published columns in all: "
          f"{len(hx.loc[C[C.type == 'Mi1'].id].drop_duplicates())}")
    cmap = CM.ColumnMap(grid, Kg, F)
    print(f"    columns: {len(grid)} ({int(grid.virtual.sum())} virtual); spacing {cmap.spacing:.2f} um at depth 0.5")
    rows = []
    for t_ in sorted(set(C.type)):
        R = cell_columns(cmap, S[S.cell.isin(C[C.type == t_].id)]).merge(hx, left_on="cell", right_index=True)
        on = R[R.col >= 0]
        want = on[["p", "q"]].to_numpy() @ M.T + t
        got = on[["hex1", "hex2"]].to_numpy()
        d1 = np.abs(want - got).max(axis=1)
        rows.append(dict(type=t_, cells=len(R), on_map=len(on) / len(R), same_column=float((d1 == 0).mean()),
                         within_1=float((d1 <= 1).mean()), share_in_column=float(on.share.median())))
    T = pd.DataFrame(rows)
    print("(2) cells of each type assigned by their ME synapses vs their published column:")
    print(T.round(3).to_string(index=False))
    rng = np.random.default_rng(0)
    rob = []
    for drop, jit in ((0.0, 0.0), (0.2, 0.5), (0.4, 0.5), (0.4, 1.0), (0.5, 1.0)):
        keep = rng.random(len(pins)) >= drop
        P2, K2 = pins[keep].reset_index(drop=True).copy(), knots[keep].copy()
        sh = rng.normal(0, jit / np.sqrt(3), (len(P2), 3))
        P2[["rx", "ry", "rz"]] += sh
        K2 += sh[:, None, :]
        g2, k2, i2 = CM.grow_best(P2, K2, verbose=lambda *_: None)
        G2 = g2[~g2.virtual]
        M2, t2, ex2 = CM.integer_map(G2[["p", "q"]].to_numpy(), hx.loc[G2.cell.astype(int)].to_numpy())
        cm2 = CM.ColumnMap(g2, k2, F)
        res = {}
        for tt in ("Mi9", "L1", "Tm9"):
            R = cell_columns(cm2, S[S.cell.map(typ) == tt]).merge(hx, left_on="cell", right_index=True)
            on = R[R.col >= 0]
            d1 = np.abs((on[["p", "q"]].to_numpy() @ M2.T + t2) - on[["hex1", "hex2"]].to_numpy()).max(axis=1)
            res[f"{tt}_on_map"], res[f"{tt}_same"], res[f"{tt}_within1"] = len(on) / len(R), float((d1 == 0).mean()), \
                float((d1 <= 1).mean())
        rob.append(dict(anchors_dropped=drop, jitter_um=jit, pins=len(P2), on_grid=len(G2), exact=ex2,
                        virtual=int(g2.virtual.sum()), **res))
    print("(3) with anchors removed and jittered (virtual columns fill the gaps):")
    print(pd.DataFrame(rob).round(3).to_string(index=False))
    CM.save(os.path.join(d, "columns_fly.tsv"), grid, Kg)
    T.to_csv(os.path.join(d, "columns_fly_test.tsv"), sep="\t", index=False)
    pd.DataFrame(rob).to_csv(os.path.join(d, "columns_fly_robust.tsv"), sep="\t", index=False)
    np.savez(os.path.join(d, "columns_fly_axes.npz"), M=M, t=t)


def cmd_aedes(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    F = fr["faces"]["ME"]
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
    K["cell"] = K.cell.astype("int64")
    typ = dict(zip(K.cell, K.cluster))
    S = fr["sites"]
    S = S[S.cell.isin(typ) & (S.reg == "ME")]
    anchors = set(K.cell[K.anchor])
    pins, knots = CM.make_pins(S[S.cell.isin(anchors)], F, min_sites=100)
    print(f"anchors: {len(anchors)} cells of the anchor type (clusters {sorted(set(K.cluster[K.anchor]))}); paths "
          f"{len(pins)}; sites / cell {pins.n.median():.0f}, lateral rms {pins.lat_rms.median():.2f} um")
    grid, Kg, info = CM.grow_best(pins, knots)
    cmap = CM.ColumnMap(grid, Kg, F)
    print(f"columns: {int((~grid.virtual).sum())} with an anchor + {int(grid.virtual.sum())} virtual = {len(grid)}; "
          f"spacing {cmap.spacing:.2f} um at depth 0.5; anchors left off the grid: {len(info['off'])}; site conflicts "
          f"{info['conflicts']}")
    b1 = np.linalg.norm(grid[["b1x", "b1y", "b1z"]].to_numpy(float), axis=1)
    b2 = np.linalg.norm(grid[["b2x", "b2y", "b2z"]].to_numpy(float), axis=1)
    cosb = (grid[["b1x", "b1y", "b1z"]].to_numpy(float) * grid[["b2x", "b2y", "b2z"]].to_numpy(float)).sum(1) / (b1 * b2)
    print(f"lattice: |b1| {np.median(b1):.2f} um (10-90% {np.percentile(b1, 10):.2f}-{np.percentile(b1, 90):.2f}), |b2| "
          f"{np.median(b2):.2f} ({np.percentile(b2, 10):.2f}-{np.percentile(b2, 90):.2f}), angle between them "
          f"{np.degrees(np.arccos(np.median(cosb))):.0f} deg; p range {grid.p.min()}..{grid.p.max()}, q range "
          f"{grid.q.min()}..{grid.q.max()}")
    CM.save(os.path.join(d, "columns.tsv"), grid, Kg)
    pd.DataFrame({"cell": info["off"]}).to_csv(os.path.join(d, "columns_off_grid.tsv"), sep="\t", index=False)
    cc = cell_columns(cmap, S)
    cc["cluster"] = cc.cell.map(typ)
    cc.to_csv(os.path.join(d, "column_cells.tsv"), sep="\t", index=False)
    n_col = len(grid)
    rows = []
    for t_, g in cc[cc.col >= 0].groupby("cluster"):
        k = g.col.value_counts()
        rows.append(dict(cluster=t_, cells=int((cc.cluster == t_).sum()), on_map=len(g), columns_with_one=int((k == 1).sum()),
                         columns_with_two_plus=int((k >= 2).sum()), share_of_columns=float(len(k) / n_col),
                         median_share_in_column=float(g.share.median())))
    print("cells per column, by cluster (home column = the column holding most of a cell's medulla sites):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    Ti = fr["t45_in"]
    t4 = Ti[(Ti.post_type == "T4") & (Ti.reg == "ME")]
    col, pq, frac, dist = cmap.assign(t4[["x", "y", "z"]].to_numpy(float))
    home = pd.DataFrame({"cell": t4.post.to_numpy(), "col": col})
    home = home[home.col >= 0].groupby("cell").col.agg(lambda x: x.value_counts().index[0])
    k = home.value_counts()
    print(f"T4 dendrites on the map: {len(home)} of {t4.post.nunique()}; in {len(k)} of {n_col} columns; per column "
          f"median {k.median():.0f} (columns with 3-5: {((k >= 3) & (k <= 5)).mean():.0%}; fly: 4 per column)")


if __name__ == "__main__":
    if sys.argv[1] == "fly":
        cmd_fly()
    else:
        cmd_aedes(sys.argv[2])
