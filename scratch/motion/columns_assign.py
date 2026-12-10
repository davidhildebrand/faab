"""Columns without a lattice: typed-capacity assignment of the columnar cells to column centres, and a neighbour graph
(David 2026-12-09: "It would be nice to have a regular grid if one actually exists for some feature, but maybe we need
to take a different approach to getting there than was done for the Drosophila datasets"; to-do item 'column
assignment with a neighbor graph'). The idea is the photoreceptor grouping's (scripts/pr_groups/ommatidia.py): a
column holds AT MOST ONE cell of each one-per-column type, so several types together fix a column's centre better
than any one cell, and a column is an identity (its members), not a lattice address.

Input: one home position per cell on the medulla's flat chart (um) and its type.
  centres   start = the cells of the anchor type (the most numerous one-per-column type). Per other type: one-to-one
            assignment of its cells to centres (Hungarian, cost = distance, nothing beyond RMAX spacings). A centre =
            the mean of its members' positions; repeated ITER times. Cells left over that sit together (>= 2 types
            within RMAX of each other, none of them near a centre) found a NEW centre: a column whose anchor cell is
            missing.
  graph     Delaunay triangulation of the centres on the chart, edges longer than EDGE spacings dropped (holes, rim).
            Distance between two columns = steps along the graph.
  checks    per type: share assigned, distance to the centre; per centre: how many types it holds; regularity of
            the centres (ct1_terminals.lattice_stats) against the anchors alone.
Fly test ('fly'): Mi1 as the anchor + the test types of fly_gather.py (L1, L2, Mi4, Mi9, Tm1, Tm2, Tm9, C3, Tm20) with
their PUBLISHED columns: share of cells put in the column of the Mi1 with the same published column, and share of
graph edges that join published neighbours.
Aedes ('aedes RUN'): the shape clusters of aedes_cluster.py that pass the one-per-column test (the Mi1-like anchors
c01 + c09; c02, c03, c04, c06) and the labeled lamina terminals (L1-L5, R7, R8), on the chart of aedes_map.py.
Registration test ('register fly' | 'register RUN'): do the types share columns at all? Slab by slab in depth (no
position carried along the column axis), every pair of types: distance to the nearest cell of the other type, and
the share of cells with EXACTLY ONE cell of the other type within PAIR spacings, both against the type moved rigidly
by 3 spacings.
RESULTS 2026-12-09. Fly: 98.3% of 7,764 cells in the column of the Mi1 with the same published column; distance to
the centre 0.07-0.11 spacings against 0.25-0.28 for the moved control; one-to-one gain +0.20 (median over pairs), 55
of 82 pairs >= 0.15; 87% of graph edges join first-ring neighbours. Aedes: the assignment runs (761 columns) but the
distances equal the control (0.22-0.28 vs 0.22-0.26), with the Mi1-like cells or with c02 as the anchor; one-to-one
gain +0.04, 2 of 62 pairs >= 0.15 (L4-L5 +0.20 / +0.30, L3-L4 +0.13). So the Aedes columns.tsv is a graph of the
anchor cells, NOT yet a set of shared columns. At the medulla's distal face (depth 0.1) all types sit together, but
several cells of one type too (nearest same-type cell 0.25 spacings): axon fascicles, not columns.
Writes figures/motion/<run>/columns.tsv (centre, position, members by type), column_members.tsv, column_edges.tsv,
columns.png (with --anchor X: columns_X.*), column_register.tsv.
Usage: columns_assign.py fly | aedes RUN [--anchor TYPE --types A,B,...] | register fly | register RUN"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct1_terminals as CT  # noqa: E402
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402

RMAX = 0.6    # spacings: how far a cell may sit from its column's centre
PAIR = 0.55   # spacings: 'in the same column' for the one-to-one pairing test
EDGE = 1.7    # spacings: longest graph edge kept
ITER = 6
X = ["x", "y", "z"]


def assign(cells, anchor, spacing, verbose=print):
    """cells: DataFrame(cell, type, u, v) of one-per-column types. Returns (centres DataFrame(col, u, v, n_types,
    has_anchor), members DataFrame(cell, type, col, dist) with col = -1 for unassigned cells)"""
    r = RMAX * spacing
    types = [anchor] + [t for t in cells.type.value_counts().index if t != anchor]
    P = {t: cells[cells.type == t][["u", "v"]].to_numpy(float) for t in types}
    ids = {t: cells[cells.type == t].cell.to_numpy() for t in types}
    C = P[anchor].copy()
    founder = [("anchor", k) for k in range(len(C))]
    asg = {}
    for it in range(ITER + 1):
        asg = {anchor: np.arange(len(P[anchor]))}       # an anchor cell IS its column
        for t in types[1:]:
            D = np.linalg.norm(P[t][:, None, :] - C[None, :, :], axis=2)
            M = np.where(D <= r, D, 1e6)
            ri, ci = linear_sum_assignment(M)
            a = np.full(len(P[t]), -1)
            ok = M[ri, ci] < 1e6
            a[ri[ok]] = ci[ok]
            asg[t] = a
        if it == ITER:
            break
        # new centres from leftover cells of >= 2 types that sit together (once, after the first pass)
        if it == 0:
            left = [(t, k) for t in types[1:] for k in np.where(asg[t] < 0)[0]]
            if left:
                Q = np.array([P[t][k] for t, k in left])
                tr = cKDTree(Q)
                used, new = set(), []
                order = np.argsort([-len(tr.query_ball_point(q, r)) for q in Q])
                for j in order:
                    if j in used:
                        continue
                    grp, seen = [j], {left[j][0]}
                    for m in sorted(tr.query_ball_point(Q[j], r), key=lambda m: np.linalg.norm(Q[m] - Q[j])):
                        if m not in used and m != j and left[m][0] not in seen:
                            grp.append(m)
                            seen.add(left[m][0])
                    if len(grp) >= 2:
                        used.update(grp)
                        new.append(Q[grp].mean(axis=0))
                if new:
                    C = np.vstack([C, np.array(new)])
                    founder += [("consensus", k) for k in range(len(new))]
                    verbose(f"   new centres without an anchor cell (>= 2 other types together): {len(new)}")
                    continue
        # centres = mean of their members (anchor centres keep the anchor as one member)
        S, N = np.zeros_like(C), np.zeros(len(C))
        for t in types:
            a = asg[t] if t != anchor else np.arange(len(P[anchor]))
            m = a >= 0
            np.add.at(S, a[m], P[t][m])
            np.add.at(N, a[m], 1)
        C = np.where(N[:, None] > 0, S / np.maximum(N, 1)[:, None], C)
    rows = []
    for t in types:
        a = asg[t]
        dist = np.where(a >= 0, np.linalg.norm(P[t] - C[np.maximum(a, 0)], axis=1), np.nan)
        rows.append(pd.DataFrame({"cell": ids[t], "type": t, "col": a, "dist": dist}))
    Mm = pd.concat(rows, ignore_index=True)
    nt = Mm[Mm.col >= 0].groupby("col").type.nunique()
    cen = pd.DataFrame({"col": np.arange(len(C)), "u": C[:, 0], "v": C[:, 1],
                        "n_types": nt.reindex(np.arange(len(C))).fillna(0).astype(int).to_numpy(),
                        "has_anchor": [f[0] == "anchor" for f in founder]})
    return cen, Mm


def null_dist(cells, anchor, spacing, n=3, seed=0):
    """control for 'the types share columns': every non-anchor type moved rigidly by its own random vector of 3
    spacings (each type's mosaic stays, their registration goes), then the same assignment. Returns per type the
    median distance to the centre (spacings) and the share assigned, averaged over n draws. An assignment within
    RMAX is nearly certain by chance, so only a distance well below this control shows shared columns"""
    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(n):
        c = cells.copy()
        for t in c.type.unique():
            if t == anchor:
                continue
            ang = rng.uniform(0, 2 * np.pi)
            m = (c.type == t).to_numpy()
            c.loc[m, "u"] += 3 * spacing * np.cos(ang)
            c.loc[m, "v"] += 3 * spacing * np.sin(ang)
        _, Mm = assign(c, anchor, spacing, verbose=lambda *_: None)
        g = Mm.groupby("type")
        acc.append(pd.DataFrame({"null_dist": g.dist.median() / spacing, "null_assigned": g.col.apply(lambda v: (v >= 0).mean())}))
    return sum(acc) / n


def graph(cen, spacing):
    """Delaunay edges between centres, long ones dropped: DataFrame(a, b, length)"""
    uv = cen[["u", "v"]].to_numpy(float)
    tri = Delaunay(uv)
    e = np.unique(np.sort(np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]]), axis=1), axis=0)
    ln = np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1)
    k = ln <= EDGE * spacing
    return pd.DataFrame({"a": cen.col.to_numpy()[e[k, 0]], "b": cen.col.to_numpy()[e[k, 1]], "length": ln[k]})


def hops(edges, n, sources):
    """graph distance (steps) from each source column to every column: array [len(sources), n]"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path
    G = coo_matrix((np.ones(len(edges)), (edges.a.to_numpy(), edges.b.to_numpy())), shape=(n, n))
    return shortest_path(G, directed=False, unweighted=True, indices=sources)


def report(cen, Mm, E, spacing, anchor, cells=None, verbose=print):
    rows = []
    for t, g in Mm.groupby("type", sort=False):
        ok = g.col >= 0
        rows.append(dict(type=t, cells=len(g), assigned=float(ok.mean()),
                         dist_median_spacings=float(g.dist[ok].median() / spacing) if ok.any() else np.nan,
                         dist_90=float(g.dist[ok].quantile(.9) / spacing) if ok.any() else np.nan))
    T = pd.DataFrame(rows)
    if cells is not None:
        T = T.merge(null_dist(cells, anchor, spacing).reset_index(), on="type", how="left")
        T.loc[T.type == anchor, ["null_dist", "null_assigned"]] = np.nan
    verbose(T.round(2).to_string(index=False))
    deg = pd.concat([E.a, E.b]).value_counts().reindex(cen.col).fillna(0)
    verbose(f"   columns: {len(cen)} ({int(cen.has_anchor.sum())} with an anchor cell, {int((~cen.has_anchor).sum())} "
            f"from other types only); types per column: median {cen.n_types.median():.0f}, "
            + ", ".join(f"{k} types {v:.0%}" for k, v in (cen.n_types.value_counts(normalize=True).sort_index()).items()))
    verbose(f"   graph: {len(E)} edges, median length {E.length.median() / spacing:.2f} spacings; neighbours per column: "
            + ", ".join(f"{int(k)}: {v:.0%}" for k, v in deg.value_counts(normalize=True).sort_index().items() if v >= 0.03))
    full = cen[cen.n_types >= 3]
    a = CT.lattice_stats(cen[cen.has_anchor][["u", "v"]].to_numpy(float))
    b = CT.lattice_stats(full[["u", "v"]].to_numpy(float)) if len(full) > 50 else None
    verbose(f"   regularity of the centres (nearest-neighbour mean / sd, Voronoi-area CV, six neighbours): all anchor "
            f"columns {a['nn_regularity']:.1f}, {a['area_cv']:.2f}, {a['six_neighbours']:.0%}"
            + (f"; columns with >= 3 types ({len(full)}) {b['nn_regularity']:.1f}, {b['area_cv']:.2f}, {b['six_neighbours']:.0%}" if b else ""))
    return T


def save(d, cen, Mm, E, spacing, title, suffix=""):
    wide = Mm[Mm.col >= 0].pivot_table(index="col", columns="type", values="cell", aggfunc="first")
    out = cen.merge(wide.astype("Int64").reset_index(), on="col", how="left")
    out.to_csv(os.path.join(d, f"columns{suffix}.tsv"), sep="\t", index=False)
    Mm.to_csv(os.path.join(d, f"column_members{suffix}.tsv"), sep="\t", index=False)
    E.to_csv(os.path.join(d, f"column_edges{suffix}.tsv"), sep="\t", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots(figsize=(22, 12))
    uv = cen.set_index("col")[["u", "v"]]
    ax.add_collection(LineCollection(np.stack([uv.loc[E.a].to_numpy(), uv.loc[E.b].to_numpy()], axis=1), colors="#bbbbbb", lw=0.7))
    sc = ax.scatter(cen.u, cen.v, c=cen.n_types, s=np.where(cen.has_anchor, 34, 60), marker="o", cmap="cividis", vmin=1,
                    vmax=max(3, int(cen.n_types.max())), edgecolors=np.where(cen.has_anchor, "none", "#D55E00"), linewidths=1.6)
    plt.colorbar(sc, ax=ax, label="one-per-column types in the column", shrink=0.6)
    ax.set_aspect("equal")
    ax.set_title(f"{title}: {len(cen)} columns (orange ring = no anchor cell, found from other types), neighbour graph; um")
    plt.tight_layout()
    plt.savefig(os.path.join(d, f"columns{suffix}.png"), dpi=70)
    plt.close(fig)
    print(f"   written columns{suffix}.tsv, column_members{suffix}.tsv, column_edges{suffix}.tsv, columns{suffix}.png in {d}")


# ------------------------------------------------------------------ fly test
def fly():
    d = run_dir("fly")
    F = FT.fly_faces()["ME"]
    cc = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    cs = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    P = CT.slide(F, cs[X].to_numpy(float), 0.5)
    cs = cs.assign(sx=P[:, 0], sy=P[:, 1], sz=P[:, 2])
    n = cs.groupby("cell").size()
    H = cs[cs.cell.isin(n.index[n >= 8])].groupby("cell")[["sx", "sy", "sz"]].median()
    H = H.join(cc.set_index("id")[["type", "hex1", "hex2"]], how="inner").reset_index(names="cell")
    A = H[H.type == "Mi1"]
    fm = CM.FlatMap(A[["sx", "sy", "sz"]].to_numpy(float))
    fm.uv = fm.uv / fm.isometry()[0][0]
    uv = fm.to_flat(H[["sx", "sy", "sz"]].to_numpy(float))[0]
    H["u"], H["v"] = uv[:, 0], uv[:, 1]
    sp = float(np.sqrt(np.nanmedian(fm._voronoi_areas()) / (np.sqrt(3) / 2)))   # after the rescale to um
    print(f"fly: {len(H):,} cells of {H.type.nunique()} types with a published column; one column = {sp:.2f} um")
    cen, Mm = assign(H[["cell", "type", "u", "v"]], "Mi1", sp)
    E = graph(cen, sp)
    report(cen, Mm, E, sp, "Mi1", cells=H[["cell", "type", "u", "v"]])
    hexof = H.set_index("cell")[["hex1", "hex2"]]
    anc = Mm[Mm.type == "Mi1"].set_index("col").cell
    Mm["col_hex1"] = hexof.hex1.reindex(anc.reindex(Mm.col).to_numpy()).to_numpy()
    Mm["col_hex2"] = hexof.hex2.reindex(anc.reindex(Mm.col).to_numpy()).to_numpy()
    Mm["hex1"], Mm["hex2"] = hexof.hex1.reindex(Mm.cell).to_numpy(), hexof.hex2.reindex(Mm.cell).to_numpy()
    o = Mm[(Mm.type != "Mi1") & (Mm.col >= 0) & Mm.col_hex1.notna()]
    same = (o.hex1 == o.col_hex1) & (o.hex2 == o.col_hex2)
    print("fly test: assigned cells in the column of the Mi1 with the same published column:")
    print((same.groupby(o.type).mean().rename("same_column").to_frame().assign(cells=o.groupby("type").size())).round(3).to_string())
    print(f"   all types: {same.mean():.1%} of {len(o):,} assigned cells ({(Mm.type != 'Mi1').sum():,} cells in all)")
    ch = cen.set_index("col").join(anc.rename("mi1")).join(hexof, on="mi1")
    dh = np.c_[ch.hex1.reindex(E.a).to_numpy() - ch.hex1.reindex(E.b).to_numpy(),
               ch.hex2.reindex(E.a).to_numpy() - ch.hex2.reindex(E.b).to_numpy()]
    dh = dh[~np.isnan(dh).any(axis=1)].astype(int)
    dh = np.where((dh[:, :1] < 0) | ((dh[:, :1] == 0) & (dh[:, 1:] < 0)), -dh, dh)
    vc = pd.Series([tuple(v) for v in dh]).value_counts(normalize=True)
    print("   graph edges by the published-column step they join: "
          + ", ".join(f"({int(k[0])}, {int(k[1])}) {v:.0%}" for k, v in vc.head(5).items())
          + f"; the three commonest steps (the lattice's neighbours) cover {vc.head(3).sum():.0%} of {len(dh):,} edges")
    save(d, cen, Mm, E, sp, "fly medulla (Mi1 anchors)")


# ------------------------------------------------------------------ Aedes
ONE = {"c01": "Mi1-like", "c09": "Mi1-like", "c02": "c02", "c03": "c03", "c04": "c04", "c06": "c06",
       "L1": "L1", "L2": "L2", "L3": "L3", "L4": "L4", "L5": "L5", "R7": "R7", "R8": "R8"}


def aedes(run, anchor="Mi1-like", types=None):
    """anchor / types: which one-per-column types build the columns. The register test (2026-12-09) found the
    lamina terminals L1-L5 and the clusters c02, c04 (c03 weaker) in register with each other, and the Mi1-like
    cells and c06 in register with none of them: 'aedes RUN --anchor c02 --types L1,L2,L3,L4,L5,c02,c03,c04'"""
    d = run_dir(run)
    H = pd.read_csv(os.path.join(d, "home_positions.tsv"), sep="\t")
    A = pd.read_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t")
    fm = CM.FlatMap(A[X].to_numpy(float), uv=A[["u", "v"]].to_numpy(float))
    H = H[H.group.isin(ONE)].copy()
    H["type"] = H.group.map(ONE)
    H.loc[H.cell.isin(A.cell), "type"] = "Mi1-like"
    H = H[(H.type != "Mi1-like") | H.cell.isin(A.cell)]          # the anchors of aedes_map.py only
    H = H[H.unit_dist < 3.0]                                      # on the chart
    if types:
        H = H[H.type.isin(types)]
    print(f"Aedes run {run}: {len(H):,} cells of one-per-column types on the chart; one column = {fm.spacing:.2f} um "
          f"(the Mi1-like cells' spacing); anchor type {anchor}")
    print(H.type.value_counts().to_string())
    cen, Mm = assign(H[["cell", "type", "u", "v"]], anchor, fm.spacing)
    E = graph(cen, fm.spacing)
    report(cen, Mm, E, fm.spacing, anchor, cells=H[["cell", "type", "u", "v"]])
    full = cen[cen.n_types >= 3]
    if len(full) > 30:
        nn = cKDTree(full[["u", "v"]].to_numpy(float)).query(full[["u", "v"]].to_numpy(float), k=2)[0][:, 1]
        print(f"   columns with >= 3 types: {len(full)}; nearest such column {np.median(nn):.2f} um (median), "
              f"regularity {nn.mean() / nn.std():.1f}")
    save(d, cen, Mm, E, fm.spacing, f"Aedes right medulla, run {run} ({anchor} anchors)",
         suffix="" if anchor == "Mi1-like" else f"_{anchor}")


# ------------------------------------------------------------------ registration of the types at one depth
def register(S, types, anchor, F, spacing, title, half=0.04, min_sites=4, verbose=print):
    """do the one-per-column types sit in the SAME columns? Tested slab by slab in depth, so that no position is
    carried far along the column axis (the assignment's home positions are): per slab (depth c +- half), every
    cell's median site position (slid to c: at most a few um), on a chart of all the slab's sites. For each type:
    distance from its cells to the nearest anchor cell, against the same after moving the type rigidly by 3 spacings
    (12 directions). Registered types sit far closer to an anchor than the moved copy does."""
    S = S[S.depth.notna()]
    rows = []
    for c in np.arange(0.10, 0.91, 0.10):
        g = S[np.abs(S.depth - c) < half]
        if len(g) < 3000:
            continue
        P = CT.slide(F, g[X].to_numpy(float), float(c))
        g = g.assign(sx=P[:, 0], sy=P[:, 1], sz=P[:, 2])
        rng = np.random.default_rng(0)
        fm = CT.build_chart(P[rng.choice(len(P), min(60000, len(P)), replace=False)])
        gt = g[g.cell.isin(types.index)]
        n = gt.groupby("cell").size()
        H = gt[gt.cell.isin(n.index[n >= min_sites])].groupby("cell")[["sx", "sy", "sz"]].median()
        if len(H) < 100:
            continue
        _, uv, on = CT.chart(H.to_numpy(float), fm)
        H = H[on].assign(u=uv[on, 0], v=uv[on, 1], type=types.reindex(H.index[on]).to_numpy())
        for ref, hr in H.groupby("type"):                    # every type in turn as the reference
            A = hr[["u", "v"]].to_numpy(float)
            if len(A) < 60:
                continue
            ta = cKDTree(A)
            own = ta.query(A, k=2)[0][:, 1]
            for t, h in H[H.type != ref].groupby("type"):
                if len(h) < 40:
                    continue
                Q = h[["u", "v"]].to_numpy(float)

                def inside(V):
                    """distances to the nearest reference cell, for the points INSIDE the reference type's field
                    (their third-nearest reference cell within 1.6 spacings: surrounded, not at the rim). The same
                    rule for the cells and for their moved copies, or a patchy field (the labeled lamina terminals
                    cover part of the eye) makes the moved copies look far away"""
                    dd = ta.query(V, k=3)[0]
                    return dd[dd[:, 2] < 1.6 * spacing, 0]

                def one(V):
                    """share of the inside points with EXACTLY ONE reference cell within PAIR spacings. Cells of a
                    column cannot sit on top of each other, so two types of one column are a fixed fraction of a
                    spacing apart, not at distance 0: one-to-one pairing shows as 'exactly one partner nearby' far
                    more often than for independent mosaics, whatever the offset inside the column"""
                    dd = ta.query(V, k=3)[0]
                    cnt = np.array([len(x) for x in ta.query_ball_point(V[dd[:, 2] < 1.6 * spacing], PAIR * spacing)])
                    return float((cnt == 1).mean()) if len(cnt) else np.nan

                obs = inside(Q)
                if len(obs) < 40:
                    continue
                moved = [Q + 3 * spacing * np.array([np.cos(a_), np.sin(a_)]) for a_ in np.arange(12) * np.pi / 6]
                nul = np.concatenate([inside(V) for V in moved])
                if len(nul) < 40:
                    continue
                one_obs, one_nul = one(Q), float(np.nanmean([one(V) for V in moved]))
                rows.append(dict(depth=round(float(c), 2), ref=ref, type=t, refs=len(A), cells=len(obs),
                                 to_ref=float(np.median(obs) / spacing), moved=float(np.median(nul) / spacing),
                                 within_quarter=float(np.mean(obs < 0.25 * spacing)),
                                 moved_within_quarter=float(np.mean(nul < 0.25 * spacing)),
                                 exactly_one=one_obs, moved_exactly_one=one_nul,
                                 ref_to_ref=float(np.median(own) / spacing)))
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    if not len(T):
        verbose("   no slab with enough cells")
        return T
    T["ratio"] = T.to_ref / T.moved
    a = T[T.ref == anchor]
    verbose(f"\n{title}: distance from a type's cells to the nearest {anchor} cell at the same depth (spacings), and the "
            "same after moving the type by 3 spacings ('moved'); share within a quarter spacing. Each type's best depth:")
    verbose(a.sort_values("ratio").drop_duplicates("type").drop(columns="ref").round(2).to_string(index=False))
    best = T.sort_values("ratio").drop_duplicates(["ref", "type"])
    M = best.pivot(index="type", columns="ref", values="ratio")
    verbose("\nevery pair of types at its best depth: distance to the nearest cell of the reference type (columns) / the "
            "same after moving (1 = not registered, well below 1 = the two types share columns):")
    verbose(M.round(2).to_string())
    verbose(f"pairs with a ratio below 0.7: {int((best.ratio < 0.7).sum())} of {len(best)}; median ratio {best.ratio.median():.2f}")
    T["one_gain"] = T.exactly_one - T.moved_exactly_one
    deep = T[T.depth >= 0.15]          # not the distal face: there the axons run in fascicles, which is not columns
    b1 = deep.sort_values("one_gain", ascending=False).drop_duplicates(["ref", "type"])
    verbose(f"\none-to-one pairing (depth >= 0.2): share of a type's cells with exactly one cell of the reference type "
            f"within {PAIR} spacings, minus the same after moving; every pair at its best depth (0 = independent "
            "mosaics; the table's own species comparison is the scale):")
    verbose(b1.pivot(index="type", columns="ref", values="one_gain").round(2).to_string())
    verbose(f"median gain {b1.one_gain.median():.2f}; pairs with a gain of 0.15 or more: {int((b1.one_gain >= 0.15).sum())} of {len(b1)}")
    verbose("by depth (median over pairs): " + ", ".join(
        f"{k:.1f}: ratio {v.ratio.median():.2f}, gain {v.one_gain.median():+.2f} ({len(v)} pairs)" for k, v in T.groupby("depth")))
    return T


def register_fly():
    d = run_dir("fly")
    F = FT.fly_faces()["ME"]
    cc = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    cs = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    cs = cs.assign(depth=F.depth(cs[X].to_numpy(float))[0])
    T = register(cs, cc.set_index("id").type, "Mi1", F, 7.61, "fly medulla")
    T.to_csv(os.path.join(d, "column_register.tsv"), sep="\t", index=False)


def register_aedes(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    S = fr["sites"]
    S = S[S.reg == "ME"]
    H = pd.read_csv(os.path.join(d, "home_positions.tsv"), sep="\t")
    A = pd.read_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t")
    H = H[H.group.isin(ONE)]
    types = H.set_index("cell").group.map(ONE)
    types = types[(types != "Mi1-like") | types.index.isin(A.cell)]
    T = register(S, types, "Mi1-like", fr["faces"]["ME"], 6.81, f"Aedes right medulla, run {run}")
    T.to_csv(os.path.join(d, "column_register.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:2] == ["register", "fly"]:
        register_fly()
    elif len(a) >= 2 and a[0] == "register":
        register_aedes(a[1])
    elif a and a[0] == "fly":
        fly()
    elif len(a) >= 2 and a[0] == "aedes":
        aedes(a[1], anchor=a[a.index("--anchor") + 1] if "--anchor" in a else "Mi1-like",
              types=a[a.index("--types") + 1].split(",") if "--types" in a else None)
    else:
        sys.exit(__doc__)
