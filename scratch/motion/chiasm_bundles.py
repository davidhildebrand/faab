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
CORRECTION (2026-12-10, chiasm_patch.py: full-resolution cross-sections of one patch each): there are NO ribs and
no dropped axis in those patches. The fibers are a continuous packed field and the map is kept in both directions.
The 'one axis kept (R2 0.94-0.98), the other dropped' above came from the distorted flat chart of the midpoints, and
the groups / ribs from L2 paths that pass a median ~1 um (a quarter > 2.3-2.8 um) from the real fiber. Read the
RESULTS above and below as what the coarse skeletons show, not as anatomy; the 3D-distance numbers (nearest fiber,
group thickness) stand as measured.
'sharp' (2026-12-10, David: "Go ahead with the chiasm: sharpen positions and count the ribs"): see sharp().
RESULTS: (a) the dendrite's synapse centroid, corrected per lobula-plate layer, is NOT sharper than the skeleton
base: centroids scatter 3.5-5.7 um around the base (dendrite shape, missing branches), and every group comes out
thicker with them - keep the base. (b) Fibers that run within 1.5 um of each other all the way (21% of T4, 11% of
T5) have dendrite bases in lines 1.9-2.0 um thick and 22-26 um long, close to a compact patch's 1.3-1.45 um: what
one row of ~5 columns would give. Looser groups (62-68% of the cells at 2 um) are 2.9-3.4 um thick, about two rows;
the thickness grows with the link distance with no plateau, so 'one rib = one row' is not shown. (c) No comb: the
separations of neighbouring fibers across the ribs fall off smoothly (peak / dip 0.93-0.95), so rows are not set
apart by gaps and cannot be counted. One row spacing (4.3-4.8 um on the neuropil) is only ~2.1 um in the chiasm
(magnification 2.0-2.2). (d) Rib count at the scale that IS visible: T5 11-14 ribs holding 97-98% of the fibers
(whole paths within 2.5 um: 11; midpoints within 4 um: 14) for ~34 rows of columns = about three rows a rib; T4 has
no clean count (22 groups at 4 um, 51 at 2.5 um, for ~40 rows).
Writes figures/motion/<run>/chiasm_cells.tsv (cell, type, crossing length, section and base coordinates, group),
chiasm_groups_<T4|T5>.tsv, chiasm_summary.tsv, chiasm_bundles.png; sharp: chiasm_sharp_cells_<T4|T5>.tsv,
chiasm_sharp_groups_<T4|T5>.tsv, chiasm_sharp_summary.tsv, chiasm_sharp.png.
Usage: chiasm_bundles.py RUN [sharp]"""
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
    return mid, float(L), tan, P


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


# ------------------------------------------------------------------ sharper positions, rib count (2026-12-10)
STEP, REACH = 1.0, 3.0     # um: spacing of the points along a crossing; how far apart two fibers' points may be
THRS = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
ROW = {"T4": 5.55 * np.sqrt(3) / 2, "T5": 5.0 * np.sqrt(3) / 2}   # um between neighbouring rows of columns


def resample(P, step=STEP):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    t = np.arange(0, cum[-1] + 1e-9, step)
    return np.c_[[np.interp(t, cum, P[:, k]) for k in range(3)]].T


def path_distance(paths):
    """for every pair of fibers that come within REACH: how far apart they run, averaged over each fiber's own
    crossing (a point with no point of the other fiber within REACH counts as REACH), the larger of the two
    directions. Returns (i, j, distance) with i < j. Two fibers of one rib run side by side all the way; two fibers
    that only pass each other at one spot get a distance near REACH"""
    S = [resample(P) for P in paths]
    fid = np.concatenate([np.full(len(s), k) for k, s in enumerate(S)])
    pid = np.arange(len(fid))
    n_pts = np.bincount(fid, minlength=len(paths))
    pr = cKDTree(np.vstack(S)).query_pairs(REACH, output_type="ndarray")
    A = np.vstack(S)
    dd = np.linalg.norm(A[pr[:, 0]] - A[pr[:, 1]], axis=1)
    both = pd.DataFrame({"p": np.r_[pid[pr[:, 0]], pid[pr[:, 1]]], "fi": np.r_[fid[pr[:, 0]], fid[pr[:, 1]]],
                         "fj": np.r_[fid[pr[:, 1]], fid[pr[:, 0]]], "d": np.r_[dd, dd]})
    both = both[both.fi != both.fj]
    m = both.groupby(["p", "fi", "fj"]).d.min().reset_index()
    g = m.groupby(["fi", "fj"]).d.agg(["sum", "size"]).reset_index()
    g["mean"] = (g["sum"] + REACH * (n_pts[g.fi.to_numpy()] - g["size"])) / n_pts[g.fi.to_numpy()]
    a = g[g.fi < g.fj].set_index(["fi", "fj"])["mean"]
    b = g[g.fi > g.fj].rename(columns={"fi": "fj", "fj": "fi"}).set_index(["fi", "fj"])["mean"]
    dmax = pd.concat([a, b], axis=1).fillna(REACH).max(axis=1).reset_index()
    return dmax.fi.to_numpy(), dmax.fj.to_numpy(), dmax[0].to_numpy()


def link_groups(n, i, j, dist, thr):
    from scipy.sparse.csgraph import connected_components
    k = dist < thr
    nc, comp = connected_components(coo_matrix((np.ones(int(k.sum())), (i[k], j[k])), shape=(n, n)), directed=False)
    cnt = np.bincount(comp)
    return np.where(cnt[comp] >= 2, comp, -1)


def thickness(uv):
    """(sd across the group's own long axis after taking out a curve - a quadratic along the axis -, length = 4 sd
    along the axis, direction of the axis in degrees), um"""
    c = uv - uv.mean(axis=0)
    w, U = np.linalg.eigh(np.cov(c.T))
    a, b = c @ U[:, 1], c @ U[:, 0]
    res = b - np.polyval(np.polyfit(a, b, 2 if len(a) >= 8 else 1), a)
    return float(res.std()), float(4 * a.std()), float(np.degrees(np.arctan2(U[1, 1], U[0, 1])) % 180)


def sharp(run):
    """sharper positions and a rib count:
      dendrite   the centroid of the dendrite's input synapses (many synapses: good to well under a micron) on the
                 neuropil chart, moved by the median offset between centroid and base of the cell's lobula-plate
                 layer (the subtypes' dendrites point different ways) = a sharp estimate of where the dendrite starts
      fibers     grouped by how far apart their WHOLE crossings run (path_distance), not by their midpoints
      one row?   a group's dendrites: sd across the group's long axis. One row of columns ~1-1.5 um (scatter inside
                 a column); 2 rows ~2.7; 3 rows ~4 (rows ROW um apart)
      rib count  the across-rib axis of the chiasm found locally (the 3D direction along which the dendrite
                 position changes fastest); separations of neighbouring fibers along it: a comb of ribs gives a
                 dip then a peak at the rib spacing; times the local magnification = the stripe width on the
                 neuropil, to compare with the row spacing"""
    d = run_dir(run)
    sk = pickle.load(open(fig("t4t5_tab_skels.pkl"), "rb"))
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    D = D[D.base_x.notna()]
    fr = FT.load_aedes(run)
    F, L, T = fr["faces"]["ME"], fr["lo"], fr["t45_in"]
    rows = []
    for r in D.itertuples():
        s = sk.get(str(r.root))
        if s is None or s.n_nodes < 10:
            continue
        nd = s.nodes
        idx = pd.Series(np.arange(len(nd)), index=nd.node_id.to_numpy())
        parent = np.where(nd.parent_id.to_numpy() >= 0, idx.reindex(nd.parent_id.to_numpy()).fillna(-1).to_numpy(), -1).astype(int)
        rows.append((r, nd[X].to_numpy(float) / 1000.0, parent))
    allP = np.vstack([x[1] for x in rows])
    reg_all = np.asarray(ol_meshes.assign(allP, ["ME_R", "LO_R", "LOP_R"]), dtype=object)
    cells, a = [], 0
    for r, P, parent in rows:
        reg = reg_all[a:a + len(P)]
        a += len(P)
        c = crossing(P, parent, reg, np.array([r.base_x, r.base_y, r.base_z]), "ME_R" if r.type == "T4" else "LO_R", "LOP_R")
        if c is not None:
            cells.append((r, c))
    rng = np.random.default_rng(0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(2, 3, figsize=(30, 18))
    summ = []
    for i_, (typ, reg) in enumerate((("T4", "ME"), ("T5", "LO"))):
        sel = [(r, c) for r, c in cells if r.type == typ]
        Lc = np.array([c[1] for _, c in sel])
        keep = (Lc >= np.quantile(Lc, 0.02)) & (Lc <= np.quantile(Lc, 0.98))
        sel = [x for x, k in zip(sel, keep) if k]
        b = T[(T.reg == reg) & (T.post_type == typ)][X].to_numpy(float)
        b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
        proj = (lambda P: CT.slide(F, P, 0.86)) if reg == "ME" else (lambda P: CT.to_layer(L, P, -1.5))
        fb = CT.build_chart(proj(b))
        base = np.array([[r.base_x, r.base_y, r.base_z] for r, _ in sel])
        cen = np.array([[r.cen_x, r.cen_y, r.cen_z] for r, _ in sel])
        _, buv, bon = CT.chart(proj(base), fb)
        _, cuv, con = CT.chart(proj(cen), fb)
        lay = np.array([r.layer if (r.layer in (2, 3, 4, 5) and r.layer_p >= 0.7) else 0 for r, _ in sel]).astype(int)
        ok = bon & con
        off = cuv - buv
        print(f"\n==== {typ}: {int(ok.sum()):,} cells with a crossing, a base and a centroid on the chart")
        print("   dendrite centroid minus base on the chart, by lobula-plate layer (median um; the direction a subtype's "
              "dendrite points):")
        corr = cuv.copy()
        for l_ in (2, 3, 4, 5, 0):
            m = ok & (lay == l_)
            if m.sum() < 20:
                continue
            md = np.median(off[m], axis=0)
            corr[lay == l_] = cuv[lay == l_] - md
            print(f"      layer {l_ if l_ else 'none / unsure'}: {m.sum():4d} cells, offset {np.hypot(*md):.1f} um toward "
                  f"{np.degrees(np.arctan2(md[1], md[0])):+.0f} deg; scatter around it {np.median(np.linalg.norm(off[m] - md, axis=1)):.1f} um")
        sel = [x for x, k in zip(sel, ok) if k]
        B, Cc, lay = buv[ok], corr[ok], lay[ok]
        paths = [c[3] for _, c in sel]
        mids = np.array([c[0] for _, c in sel])
        fi, fj, dist = path_distance(paths)
        print(f"   fiber pairs that come within {REACH} um: {len(dist):,}; running together (< 1.5 um apart on average): {(dist < 1.5).sum():,}")
        scan = []
        for thr in THRS:
            lb = link_groups(len(sel), fi, fj, dist, thr)
            ks = [k for k in np.unique(lb[lb >= 0]) if (lb == k).sum() >= MIN_ROW]
            if not ks:
                continue
            w = np.array([(lb == k).sum() for k in ks], float)
            tb = np.array([thickness(B[lb == k]) for k in ks])
            tc = np.array([thickness(Cc[lb == k]) for k in ks])
            nul = []
            tree = cKDTree(Cc)
            for k in ks:
                for _ in range(3):
                    nul.append(thickness(Cc[tree.query(Cc[rng.integers(len(Cc))], k=int((lb == k).sum()))[1]])[0])
            a2 = np.radians(tc[:, 2]) * 2
            scan.append(dict(together_um=thr, groups=len(ks), cells_in_them=float(np.isin(lb, ks).mean()), largest=int(w.max()),
                             median_size=float(np.median(w)), thick_base_um=float(np.average(tb[:, 0], weights=w)),
                             thick_centroid_um=float(np.average(tc[:, 0], weights=w)),
                             thick_centroid_median=float(np.median(tc[:, 0])), compact_patch_um=float(np.mean(nul)),
                             length_um=float(np.average(tc[:, 1], weights=w)),
                             direction_concentration=float(np.hypot(np.average(np.cos(a2), weights=w), np.average(np.sin(a2), weights=w)))))
        scan = pd.DataFrame(scan)
        pd.set_option("display.width", 250)
        print("   groups of fibers that run together; thickness = sd of their dendrites across the group's long axis "
              f"(one row ~1-1.5 um, two ~{np.hypot(1.5, ROW[typ] / 2):.1f}, three ~{np.hypot(1.5, ROW[typ] * np.sqrt(2 / 3)):.1f}):")
        print(scan.round(2).to_string(index=False))
        scan.assign(type=typ).to_csv(os.path.join(d, f"chiasm_sharp_groups_{typ}.tsv"), sep="\t", index=False)
        # ---- rib spacing along the local across-rib axis
        tm = cKDTree(mids)
        _, nb = tm.query(mids, k=min(40, len(mids)))
        seps, mags, perp = [], [], []
        for q in range(len(mids)):
            Xl = mids[nb[q]] - mids[nb[q]].mean(axis=0)
            Yl = Cc[nb[q]] - Cc[nb[q]].mean(axis=0)
            J, *_ = np.linalg.lstsq(Xl, Yl, rcond=None)          # 3 x 2: chiasm displacement -> neuropil displacement
            U_, s_, Vt = np.linalg.svd(J, full_matrices=False)
            n3 = U_[:, 0]                                         # 3D direction of the fastest change of the dendrite position
            mags.append(s_[0])
            perp.append(s_[1] / max(s_[0], 1e-9))
            close = tm.query_ball_point(mids[q], 10.0)
            dv = mids[close] - mids[q]
            across = dv @ n3
            along = np.linalg.norm(dv - np.outer(across, n3), axis=1)
            seps.append(np.abs(across[along < 6.0]))
        sep = np.concatenate(seps)
        sep = sep[sep > 1e-6]
        mag = float(np.median(mags))
        hist, edges = np.histogram(sep, bins=np.arange(0, 8.01, 0.25))
        from scipy.ndimage import gaussian_filter1d
        hs = gaussian_filter1d(hist.astype(float), 1.0)
        ctr = 0.5 * (edges[1:] + edges[:-1])
        w0 = (ctr > 0.4) & (ctr < 4.0)
        i0 = int(np.argmin(hs[w0])) + int(np.where(w0)[0][0])
        later = (ctr > ctr[i0]) & (ctr < 7.0)
        i1 = int(np.argmax(hs[later])) + int(np.where(later)[0][0])
        contrast = hs[i1] / max(hs[i0], 1e-9)
        print(f"   across-rib axis: the dendrite position changes {mag:.2f} um per um across the chiasm (the other axis: "
              f"{np.median(perp):.2f} of that). Separations of neighbouring fibers along it: fewest at {ctr[i0]:.2f} um, "
              f"then most at {ctr[i1]:.2f} um (peak / dip {contrast:.2f}; 1 = no comb)")
        best = scan.loc[(scan.cells_in_them >= 0.5)].sort_values("thick_centroid_um").head(1)
        thr_fig = float(best.together_um.iloc[0]) if len(best) else 1.5
        lb = link_groups(len(sel), fi, fj, dist, thr_fig)
        ks = [k for k in np.unique(lb[lb >= 0]) if (lb == k).sum() >= MIN_ROW]
        # stripes: order the groups along the mean across-stripe direction, spacing between neighbours
        tcs = np.array([thickness(Cc[lb == k]) for k in ks])
        w = np.array([(lb == k).sum() for k in ks], float)
        ang = 0.5 * np.arctan2(np.average(np.sin(2 * np.radians(tcs[:, 2])), weights=w), np.average(np.cos(2 * np.radians(tcs[:, 2])), weights=w))
        nrm = np.array([-np.sin(ang), np.cos(ang)])
        pos = np.sort([float((Cc[lb == k] @ nrm).mean()) for k in ks])
        span = float(np.ptp(Cc @ nrm))
        print(f"   for the figure and the stripe count: groups running < {thr_fig} um apart: {len(ks)} with >= {MIN_ROW} fibers; the "
              f"neuropil is {span:.0f} um across the stripes = {span / ROW[typ]:.0f} rows of columns at {ROW[typ]:.1f} um; "
              f"stripe thickness {float(np.average(tcs[:, 0], weights=w)):.1f} um, length {float(np.average(tcs[:, 1], weights=w)):.0f} um")
        summ.append(dict(type=typ, cells=len(sel), magnification=mag, sep_dip_um=float(ctr[i0]), sep_peak_um=float(ctr[i1]),
                         comb_contrast=float(contrast), groups=len(ks), together_um=thr_fig, rows_expected=span / ROW[typ],
                         thick_centroid_um=float(np.average(tcs[:, 0], weights=w)), length_um=float(np.average(tcs[:, 1], weights=w))))
        pd.DataFrame({"cell": [r.root for r, _ in sel], "type": typ, "layer": lay, "base_u": B[:, 0], "base_v": B[:, 1],
                      "dendrite_u": Cc[:, 0], "dendrite_v": Cc[:, 1], "group": lb, "mid_x": mids[:, 0], "mid_y": mids[:, 1],
                      "mid_z": mids[:, 2]}).to_csv(os.path.join(d, f"chiasm_sharp_cells_{typ}.tsv"), sep="\t", index=False)
        OK8 = np.array(["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"])
        order = sorted(ks, key=lambda k: float((Cc[lb == k] @ nrm).mean()))
        rank = {k: j for j, k in enumerate(order)}
        col = np.array([OK8[rank[k] % 8] if k in rank else "#cccccc" for k in lb])
        a0, a1, a2_ = ax[i_]
        a0.scatter(Cc[:, 0], Cc[:, 1], c=col, s=16, lw=0)
        a0.set_aspect("equal")
        a0.set_title(f"{typ}: dendrite positions on the {'medulla' if reg == 'ME' else 'lobula'} chart (um), colored by the group "
                     f"of fibers\nthe cell crosses the chiasm in ({len(ks)} groups; gray = fewer than {MIN_ROW} fibers)", fontsize=12)
        c0 = np.median(Cc, axis=0)
        mz = (np.abs(Cc - c0) < 30).all(axis=1)
        a1.scatter(Cc[mz, 0], Cc[mz, 1], c=col[mz], s=70, lw=0)
        a1.set_aspect("equal")
        a1.set_title(f"{typ}: the central 60 um of the same chart. One row of columns is {ROW[typ]:.1f} um from the next", fontsize=12)
        a2_.bar(ctr, hist, width=0.25, color="#999999")
        a2_.plot(ctr, hs, c="#0072B2", lw=2)
        a2_.set_xlabel("separation of two neighbouring fibers across the ribs, in the chiasm (um)")
        a2_.set_title(f"{typ}: a comb of ribs would give a dip and then a peak at the rib spacing", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "chiasm_sharp.png"), dpi=55)
    pd.DataFrame(summ).to_csv(os.path.join(d, "chiasm_sharp_summary.tsv"), sep="\t", index=False)
    print(f"\nwritten chiasm_sharp_cells_T4.tsv, chiasm_sharp_cells_T5.tsv, chiasm_sharp_groups_*.tsv, chiasm_sharp_summary.tsv, "
          f"chiasm_sharp.png in {d}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "sharp":
        sharp(sys.argv[1])
    else:
        main(sys.argv[1])
