"""Second optic chiasm: do the T4 / T5 fibers cross it in bundles, and does a bundle hold one row of columns?
(to-do item 'chiasm-bundle pilot'; David 2026-12-09 asked whether Shinomiya et al. 2019, 10.3389/fncir.2019.00065,
"could be used to help find columns": in the fly the columnar axons cross the second chiasm in ~25-30 glia-wrapped
bundles per optic lobe. If a bundle holds the fibers of one row of columns, bundle membership is a row number for
every cell that crosses - independent of synapses and of any lattice in the neuropil.)

No CAVE calls: the L2 skeletons of the T4 / T5 census are cached (figures/t4t5/t4t5_tab_skels.pkl, 2026-11-24 roots,
node spacing ~3 um), with the dendrite table of scratch/t4t5/t4t5_layers_dendrites.py for each cell's dendrite base.
Per cell: the skeleton path from the dendrite base (T4: medulla, T5: lobula) to the nearest node inside the lobula
plate; its stretch OUTSIDE the neuropil meshes between the two = the crossing; the crossing's midpoint (by length).
Per type:
  section   the midpoints lie on a sheet (the chiasm's mid-surface): a flat chart of it (ct1_terminals.build_chart)
  order     how well the dendrite base's position on its neuropil's chart predicts the position in the section
            (affine fit: R2 per section axis; a negative determinant = the map is mirrored, as a chiasm does)
  bundling  nearest-neighbour index of the section points (mean nearest-neighbour distance / that of random points
            of the same density: 1 = random, well below 1 = clumped) next to the dendrite bases' own; clumps by mean
            shift (bandwidth BW um)
  rows      for clumps with >= MIN_ROW cells: the shape of their dendrite bases on the neuropil chart (minor / major
            sd: a row is a thin line, ~0.2 or less; a compact patch ~0.6) against groups of as many neighbouring
            bases; and whether the clumps' long axes share one direction
  groups    fibers chained together by 3D distances between their midpoints (link distance scanned; 3 um for the
            figure): a rib of fibers is continuous along itself and apart from the next rib
RESULTS 2026-12-09 (1,596 T4 and 1,616 T5 with a crossing). The fibers run in tight fascicles (nearest fiber 0.5 /
0.7 um, dendrite bases 1.5 / 1.2 um). The crossing keeps ONE axis of the map and drops the other (R2 0.94 / 0.02 for
T4, 0.98 / 0.51 for T5): the T5 fibers cross in about a dozen ribs, each from a stripe of the lobula. At 3 um link:
60 (T4) / 47 (T5) groups with ~88% of the cells; a group's dendrite bases are 3.9-4.5 um (sd) across against 2.9-3.0
for a compact patch, i.e. stripes ~2-4 columns wide with a shared direction (concentration 0.64-0.70) - a coarse row
coordinate. NOT resolved: whether a rib splits into single rows (the dendrite base from an L2 skeleton is only good
to ~3 um, and only the midpoint of each crossing is used). The flat chart of the midpoints is distorted (they lie
along ribs, not on a filled sheet): read the section panels as a picture, the numbers come from 3D distances.
Writes figures/motion/<run>/chiasm_cells.tsv (cell, type, crossing length, section and base coordinates, group),
chiasm_groups_<T4|T5>.tsv, chiasm_summary.tsv, chiasm_bundles.png. Usage: chiasm_bundles.py RUN"""
import glob
import os
import pickle
import sys

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct1_terminals as CT  # noqa: E402
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import ol_meshes  # noqa: E402
from faab.config import fig  # noqa: E402

BW = 2.5          # um: mean-shift bandwidth for clumps of fibers in the section
MIN_ROW = 5
X = ["x", "y", "z"]


def crossing(nodes, parent, reg, base_xyz, src, dst):
    """(midpoint, length, unit tangent at the midpoint) of the skeleton's stretch outside the neuropils on the path
    from the node nearest base_xyz (inside `src`) to the nearest node inside `dst`; None when there is none"""
    n = len(nodes)
    m = parent >= 0
    w = np.linalg.norm(nodes[m] - nodes[parent[m]], axis=1)
    i, j = np.where(m)[0], parent[m]
    G = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    b = int(np.argmin(np.linalg.norm(nodes - base_xyz, axis=1)))
    tgt = np.where(reg == dst)[0]
    if not len(tgt):
        return None
    dist, pred = dijkstra(G, directed=False, indices=b, return_predecessors=True)
    t = int(tgt[np.argmin(dist[tgt])])
    if not np.isfinite(dist[t]):
        return None
    path = [t]
    while path[-1] != b and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = path[::-1]                                   # base -> lobula plate
    r = reg[path]
    last_src = max([k for k, v in enumerate(r) if v == src], default=0)
    first_dst = min([k for k, v in enumerate(r) if v == dst and k > last_src], default=None)
    if first_dst is None or first_dst - last_src < 1:
        return None
    P = nodes[path[last_src:first_dst + 1]]             # from the last node in src to the first in dst
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = seg.sum()
    if L < 2.0:
        return None
    cum = np.r_[0, np.cumsum(seg)]
    k = int(np.searchsorted(cum, L / 2) - 1)
    k = min(max(k, 0), len(seg) - 1)
    f = (L / 2 - cum[k]) / max(seg[k], 1e-9)
    mid = P[k] + f * (P[k + 1] - P[k])
    tan = (P[-1] - P[0]) / max(np.linalg.norm(P[-1] - P[0]), 1e-9)
    return mid, float(L), tan


def nn_index(uv):
    """mean nearest-neighbour distance / that of random points of the same density (density from the median
    Voronoi area of the interior points): 1 = random, < 1 clumped, > 1 evenly spaced"""
    s = CT.lattice_stats(uv)
    nn = cKDTree(uv).query(uv, k=2)[0][:, 1]
    return float(nn.mean() / (0.5 * np.sqrt(s["area_um2"]))), float(np.median(nn))


LINKS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def groups3d(M, link):
    """label per point: connected groups of points chained by 3D distances < link (-1 for single points)"""
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(M).query_pairs(link, output_type="ndarray")
    nc, comp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(M), len(M))), directed=False)
    n = np.bincount(comp)
    return np.where(n[comp] >= 2, comp, -1)


def minor_sd(uv):
    """sd of a 2D point group across its long axis (um)"""
    c = uv - uv.mean(axis=0)
    return float(np.sqrt(max(np.linalg.eigvalsh(np.cov(c.T))[0], 0)))


def shape(uv):
    """(minor / major sd, direction of the major axis in degrees 0..180) of a 2D point group"""
    c = uv - uv.mean(axis=0)
    w, U = np.linalg.eigh(np.cov(c.T))
    return float(np.sqrt(max(w[0], 0) / max(w[1], 1e-12))), float(np.degrees(np.arctan2(U[1, 1], U[0, 1])) % 180)


def main(run):
    d = run_dir(run)
    sk = pickle.load(open(fig("t4t5_tab_skels.pkl"), "rb"))
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    D = D[D.base_x.notna()]
    fr = FT.load_aedes(run)
    F, L, T = fr["faces"]["ME"], fr["lo"], fr["t45_in"]
    rows = []
    for r in D.itertuples():
        s = sk.get(str(r.root))          # the cache is keyed by the root as text
        if s is None or s.n_nodes < 10:
            continue
        nd = s.nodes
        idx = pd.Series(np.arange(len(nd)), index=nd.node_id.to_numpy())
        parent = np.where(nd.parent_id.to_numpy() >= 0, idx.reindex(nd.parent_id.to_numpy()).fillna(-1).to_numpy(), -1).astype(int)
        rows.append((r.root, r.type, nd[X].to_numpy(float) / 1000.0, parent, np.array([r.base_x, r.base_y, r.base_z])))
    allP = np.vstack([x[2] for x in rows])
    reg_all = np.asarray(ol_meshes.assign(allP, ["ME_R", "LO_R", "LOP_R"]), dtype=object)
    print(f"skeletons: {len(rows):,} T4 / T5 cells with a dendrite base ({len(allP):,} nodes); nodes inside ME / LO / LOP: "
          f"{np.mean(np.isin(reg_all, ['ME_R', 'LO_R', 'LOP_R'])):.0%}")
    out, a = [], 0
    for root, typ, P, parent, base in rows:
        reg = reg_all[a:a + len(P)]
        a += len(P)
        c = crossing(P, parent, reg, base, "ME_R" if typ == "T4" else "LO_R", "LOP_R")
        if c is None:
            continue
        out.append(dict(cell=root, type=typ, mx=c[0][0], my=c[0][1], mz=c[0][2], cross_um=c[1], tx=c[2][0], ty=c[2][1],
                        tz=c[2][2], bx=base[0], by=base[1], bz=base[2]))
    C = pd.DataFrame(out)
    print(f"cells with a crossing outside the neuropils between the dendrite's neuropil and the lobula plate: "
          + ", ".join(f"{t} {len(g):,} (crossing {g.cross_um.median():.0f} um, 10-90% {g.cross_um.quantile(.1):.0f}-{g.cross_um.quantile(.9):.0f})"
                      for t, g in C.groupby("type")))
    rng = np.random.default_rng(0)
    summ, keep = [], []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(2, 4, figsize=(36, 17))
    for i, (typ, reg) in enumerate((("T4", "ME"), ("T5", "LO"))):
        g = C[C.type == typ].copy()
        g = g[g.cross_um.between(g.cross_um.quantile(0.02), g.cross_um.quantile(0.98))]
        # the dendrite bases on their neuropil's chart
        b = T[(T.reg == reg) & (T.post_type == typ)][X].to_numpy(float)
        b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
        proj = (lambda P: CT.slide(F, P, 0.86)) if reg == "ME" else (lambda P: CT.to_layer(L, P, -1.5))
        fb = CT.build_chart(proj(b))
        _, buv, bon = CT.chart(proj(g[["bx", "by", "bz"]].to_numpy(float)), fb)
        # the section: chart of the crossings' midpoints
        M = g[["mx", "my", "mz"]].to_numpy(float)
        fs = CT.build_chart(M[CT.core(M)])
        _, suv, son = CT.chart(M, fs)
        ok = bon & son
        g = g[ok].assign(bu=buv[ok, 0], bv=buv[ok, 1], su=suv[ok, 0], sv=suv[ok, 1])
        B, S2 = g[["bu", "bv"]].to_numpy(float), g[["su", "sv"]].to_numpy(float)
        # order: affine fit base -> section
        A_ = np.c_[B, np.ones(len(B))]
        W, *_ = np.linalg.lstsq(A_, S2, rcond=None)
        res = S2 - A_ @ W
        r2 = 1 - res.var(axis=0) / S2.var(axis=0)
        det = float(np.linalg.det(W[:2]))
        scale = float(np.sqrt(abs(det)))
        ib, mb = nn_index(B)
        is_, ms = nn_index(S2)
        # sheets / bundles: fibers chained together by 3D distances between their crossing midpoints (a rib of
        # fibers is continuous along itself and separated from the next rib); the link distance is scanned
        scan = []
        for link in LINKS:
            lb = groups3d(g[["mx", "my", "mz"]].to_numpy(float), link)
            ks = [k for k in np.unique(lb[lb >= 0]) if (lb == k).sum() >= MIN_ROW]
            if not ks:
                continue
            shp = np.array([shape(B[lb == k]) for k in ks])
            thick = np.array([minor_sd(B[lb == k]) for k in ks])
            a2 = np.radians(shp[:, 1]) * 2
            wts = np.array([(lb == k).sum() for k in ks], float)
            nul_t = []
            for k in ks:
                m_ = int((lb == k).sum())
                for _ in range(3):
                    nul_t.append(minor_sd(B[cKDTree(B).query(B[rng.integers(len(B))], k=min(m_, len(B)))[1]]))
            scan.append(dict(link_um=link, groups=len(ks), cells_in_them=float(np.isin(lb, ks).mean()),
                             largest=int(wts.max()), median_size=float(np.median(wts)),
                             row_shape=float(np.average(shp[:, 0], weights=wts)),
                             row_thickness_um=float(np.average(thick, weights=wts)),
                             compact_patch_thickness_um=float(np.mean(nul_t)),
                             direction_concentration=float(np.hypot(np.average(np.cos(a2), weights=wts), np.average(np.sin(a2), weights=wts)))))
        scan = pd.DataFrame(scan)
        print("   groups of fibers by 3D link distance; 'row thickness' = sd of a group's dendrite bases across its long axis "
              "on the neuropil chart (a compact patch of as many neighbouring bases for comparison):")
        print(scan.round(2).to_string(index=False))
        scan.assign(type=typ).to_csv(os.path.join(d, f"chiasm_groups_{typ}.tsv"), sep="\t", index=False)
        best = 3.0   # um: ~90% of the fibers are in groups of >= 5 and the groups are not yet merged into a few
        lab = groups3d(g[["mx", "my", "mz"]].to_numpy(float), best)
        cen = np.array([S2[lab == k].mean(axis=0) for k in np.unique(lab[lab >= 0])])
        g["clump"] = lab
        print(f"   link distance used below and in the figure: {best} um")
        big = [k for k in np.unique(lab[lab >= 0]) if (lab == k).sum() >= MIN_ROW]
        sh = np.array([shape(B[lab == k]) for k in big]) if big else np.zeros((0, 2))
        tb = cKDTree(B)
        nul = []
        for k in big:
            m_ = int((lab == k).sum())
            for _ in range(3):
                j = rng.integers(len(B))
                nul.append(shape(B[tb.query(B[j], k=m_)[1]])[0])
        ang = np.radians(sh[:, 1]) * 2 if len(sh) else np.zeros(0)
        conc = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())) if len(ang) else np.nan
        # how far apart are the bases of two fibers of one clump, against neighbours in the section at large
        d_in = np.concatenate([np.linalg.norm(B[lab == k][:, None] - B[lab == k][None], axis=2)[np.triu_indices(int((lab == k).sum()), 1)]
                               for k in big]) if big else np.zeros(0)
        print(f"\n==== {typ}: {len(g):,} cells on both charts")
        print(f"   order: dendrite-base position predicts the section position with R2 {r2[0]:.2f} / {r2[1]:.2f} (the two "
              f"section axes); residual {np.sqrt((res ** 2).sum(axis=1)).mean():.1f} um; the section is {scale:.2f} x the "
              f"neuropil chart's scale and {'MIRRORED' if det < 0 else 'not mirrored'} (determinant {det:+.2f})")
        print(f"   bundling: nearest-neighbour index of the section points {is_:.2f} (median nearest fiber {ms:.2f} um); of the "
              f"dendrite bases {ib:.2f} ({mb:.2f} um)")
        print(f"   groups at that link: {len(cen)}; with >= {MIN_ROW} fibers: {len(big)} holding "
              f"{sum(int((lab == k).sum()) for k in big):,} cells (median {np.median([int((lab == k).sum()) for k in big]) if big else 0:.0f})")
        if len(sh):
            print(f"   rows: bases of one clump, minor / major sd: median {np.median(sh[:, 0]):.2f} (as many neighbouring "
                  f"bases: {np.median(nul):.2f}); the clumps' long axes share a direction: concentration {conc:.2f} (0 = "
                  f"none, 1 = all parallel); bases of one clump are a median {np.median(d_in):.1f} um apart")
        T2, central = CT.lattice_test(S2, lab, max(ms * 2, 3.0), min_sites=150)
        line, ls = CT.lattice_line(T2)
        print(line.replace("lattice test", "lattice test of the section points"))
        summ.append(dict(type=typ, cells=len(g), r2_a=float(r2[0]), r2_b=float(r2[1]), mirrored=det < 0, section_scale=scale,
                         nn_index_section=is_, nn_index_bases=ib, nearest_fiber_um=ms, clumps=len(cen), clumps_big=len(big),
                         row_shape=float(np.median(sh[:, 0])) if len(sh) else np.nan,
                         row_shape_null=float(np.median(nul)) if nul else np.nan, row_direction_concentration=conc, **ls))
        keep.append(g)
        a0, a1, a2, a3 = ax[i]
        for a_, col, nm in ((a0, g.bu, "u"), (a1, g.bv, "v")):
            sc = a_.scatter(g.su, g.sv, c=col, s=14, cmap="cividis", lw=0)
            plt.colorbar(sc, ax=a_, shrink=0.6, label=f"dendrite base position {nm} on the {'medulla' if reg == 'ME' else 'lobula'} chart (um)")
            a_.set_aspect("equal")
            a_.set_title(f"{typ}: where each fiber crosses the chiasm's mid-surface (um), colored by its dendrite's position {nm}")
        OK8 = np.array(["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"])
        rank = {k: j for j, k in enumerate(sorted(big, key=lambda k: B[lab == k][:, 0].mean()))}  # neighbours differ in color
        col = np.array([OK8[rank[k] % 8] if k in rank else "#cccccc" for k in lab])
        a2.scatter(S2[:, 0], S2[:, 1], c=col, s=14, lw=0)
        a2.set_aspect("equal")
        a2.set_title(f"{typ}: the same section; color = group of fibers (3D link {best} um; gray = fewer than {MIN_ROW})")
        a3.scatter(B[:, 0], B[:, 1], c=col, s=22, lw=0)
        a3.set_aspect("equal")
        a3.set_title(f"{typ}: the DENDRITE BASES on the {'medulla' if reg == 'ME' else 'lobula'} chart (um), same colors:\n"
                     "a group that is one row of columns shows as a thin stripe")
    plt.tight_layout()
    plt.savefig(os.path.join(d, "chiasm_bundles.png"), dpi=55)
    pd.concat(keep).to_csv(os.path.join(d, "chiasm_cells.tsv"), sep="\t", index=False)
    pd.DataFrame(summ).to_csv(os.path.join(d, "chiasm_summary.tsv"), sep="\t", index=False)
    print(f"\nwritten chiasm_cells.tsv, chiasm_summary.tsv, chiasm_bundles.png in {d}")


if __name__ == "__main__":
    main(sys.argv[1])
