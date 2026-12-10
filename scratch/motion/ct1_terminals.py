"""CT1 terminal map: does a regular column lattice exist at the T4 / T5 dendrite layers? (David 2026-12-09: "It would
be nice to have a regular grid if one actually exists for some feature, but maybe we need to take a different approach
to getting there than was done for the Drosophila datasets. Go ahead with the CT1 terminal map.")

Why CT1: in the fly it is ONE cell with one terminal per column in the proximal medulla (M10, on the T4 dendrites) and
one per column in the lobula (Lo1, on the T5 dendrites). So its synapse sites mark columns without any cell typing,
in both neuropils. The Aedes hexagonal grid failed on the Mi1-like anchor cells (aedes_map.py), which left open
whether the medulla has no strict lattice or whether the anchors' positions were just noisy.

Per neuropil (ME, LO) and cell (CT1, and in Aedes the CT1-like cell that covers the same field):
  sheet     every synapse site of the cell (inputs and outputs) is moved onto one thin surface: in the medulla along
            the local COLUMN axis to the median depth of the sites (AxisFrame.slide in Aedes, the Mi1 frame in the
            fly: a projection along the sheet normal would smear tilted columns); in the lobula along the normal of
            the local plane of the T5 dendrite layer (Aedes) / of the cell's own sites (fly).
  chart     a flat chart of the sheet (faab.columns.FlatMap on a random subsample of the sites - the largest connected
            piece -, every site carried over by the local affine map), rescaled so that near distances are um.
  LATTICE TEST (the result that counts; it passes on the fly): in patches of PATCH um, the 2D map of displacements
            between pairs of sites, divided by that of the same sites jittered by SIGMA um. A lattice gives peaks at
            its lattice vectors even when neighbouring terminals touch. Per patch: the three strongest peak pairs
            (3-10.5 um), their 'contrast' (mean peak height / median of the ring) and 'closure' (for the three
            shortest vectors of ANY 2D lattice, stretched or not, the middle one is the sum of the other two:
            |v1 - v2 + v3| / mean length; 0 = a lattice). Control = the same sites with every terminal moved at
            random by half a column (the clumps stay, the lattice goes).
  g(r)      the ring average of that map over the whole sheet (weak even on the fly: the terminals are elongated).
  terminals mean shift on the chart at bandwidth --h (default 2.75 um), for display and for the control. NOT a count
            of columns: on the fly the count has no plateau over the bandwidth (534-3,389), and cutting the cell by
            its branching (subtrees of the neuPrint skeleton with a small span) or along its cable (synapse-free
            gaps) gave one terminal for only ~50% of the Mi1 columns (tmp/ct1_fly_tests.py, 2026-12-09). The
            regularity numbers of the centres are printed next to a ruler (jittered hexagonal lattices).
  register  the Mi1(-like) cells' proximal positions on the same chart.

Network: none for Aedes (run folder of aedes_gather.py); the fly sites are fetched once from neuPrint optic-lobe:v1.1
(one query) and cached in figures/motion/fly/ct1_sites.parquet.
Writes figures/motion/<run>/ct1_terminals_<cell>_<ME|LO>.tsv (centres), ct1_sites_<...>.parquet (sites with u, v and
their terminal), ct1_lattice_<...>.tsv (the patches), ct1_terminals_<run>.png and ct1_terminals_summary.tsv.
Usage: ct1_terminals.py aedes RUN [--h UM] | fly [--h UM]"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, Voronoi, cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402

SIGMA = 8.0        # um: jitter of the null (more than one column)
MIN_SITES = 5      # sites for a terminal
H = 2.75           # um: mean-shift bandwidth for the display terminals
N_ANCHOR = 1500    # sites subsampled for the chart
PATCH, STEP = 25.0, 40.0   # um: half-size of a lattice-test patch, distance between patch centres
RMAX, BIN = 12.0, 0.5      # um: reach and bin of the displacement map
RING = (3.0, 10.5)         # um: where lattice peaks are looked for
MERGE = 0.2                # um: Aedes output records closer than this are one presynaptic site
FILL = 0.6                 # share of a patch's 5 um cells that must hold sites (else an edge or a hole)
X = ["x", "y", "z"]


# ------------------------------------------------------------------ geometry
def slide(F, P, d0, iters=4):
    """points moved along the frame's local column direction to depth d0 (any frame with depth() and normal())"""
    P = np.array(P, float).reshape(-1, 3)
    if hasattr(F, "slide"):
        return F.slide(P, d0, iters=iters)
    for _ in range(iters):
        d, a = F.depth(P)[0], F.normal(P)
        per_um = np.clip(F.depth(P + a)[0] - d, 2e-3, None)
        P = P + np.clip((d0 - d) / per_um, -40, 40)[:, None] * a
    return P


def to_layer(L, P, s0=None):
    """points moved along the layer's local normal onto the surface at signed distance s0 from the layer's middle
    (LayerFrame; default: the points' own median distance)"""
    P = np.asarray(P, float).reshape(-1, 3)
    s = L.signed(P)
    return P - (s - (np.median(s) if s0 is None else s0))[:, None] * L.normal(P)


def build_chart(B, seed=0):
    """FlatMap (um) of the sheet that the points B lie on: a subsample of B, its largest connected piece. B should
    FILL the sheet (the fly CT1's own sites do; the Aedes CT1's lie in sparse streaks, so there the chart is built
    on all T4 / T5 dendrite inputs of the layer)"""
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import kneighbors_graph
    B = np.asarray(B, float)
    B = B[np.isfinite(B).all(axis=1)]
    rng = np.random.default_rng(seed)
    # one candidate per 1.5 um cell: sites can coincide (in Aedes an output site is listed once per partner), and
    # coinciding anchors wreck the chart's spacing and scale
    cand = B[np.unique(np.floor(B / 1.5).astype(np.int64), axis=0, return_index=True)[1]]
    A = cand[rng.choice(len(cand), min(N_ANCHOR, len(cand)), replace=False)]
    nc, comp = connected_components(kneighbors_graph(A, 10), directed=False)
    A = A[comp == np.bincount(comp).argmax()]
    fm = CM.FlatMap(A, n_neighbors=10)
    fm.uv = fm.uv / fm.isometry()[0][0]   # flat / 3D distance for near pairs (graph paths zigzag: a little above 1)
    return fm


def chart(P, fm=None):
    """(FlatMap, uv of every point in um, mask of the points on the chart). fm = a chart built elsewhere
    (build_chart), else one is built on the points themselves"""
    P = np.asarray(P, float)
    if fm is None:
        fm = build_chart(P)
    nn = np.median(fm.tree.query(fm.P, k=2)[0][:, 1])
    on = fm.tree.query(P)[0] <= 4.0 * nn
    uv = np.full((len(P), 2), np.nan)
    uv[on] = fm.to_flat(P[on])[0]
    # a point whose nearest anchors are nearly in a line gets a wild affine map: off the chart
    lo, hi = fm.uv.min(axis=0) - 10.0, fm.uv.max(axis=0) + 10.0
    on &= np.isfinite(uv).all(axis=1) & (uv >= lo).all(axis=1) & (uv <= hi).all(axis=1)
    return fm, uv, on


def merge_close(P, r):
    """mask keeping one point of every group of points chained together by distances < r"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(P).query_pairs(r, output_type="ndarray")
    nc, comp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))), directed=False)
    keep = np.zeros(len(P), bool)
    keep[np.unique(comp, return_index=True)[1]] = True
    return keep


def core(P, k=10, factor=4.0):
    """mask of the finite points that are not strays (k-th neighbour within factor x the median such distance)"""
    fin = np.isfinite(P).all(axis=1)
    out = np.zeros(len(P), bool)
    d = cKDTree(P[fin]).query(P[fin], k=k + 1)[0][:, -1]
    out[np.where(fin)[0][d <= factor * np.median(d)]] = True
    return out


# ------------------------------------------------------------------ point-pattern statistics
def pair_corr(uv, rmax=20.0, dr=0.25, sigma=SIGMA, n_null=4, seed=0):
    """(r, g): pair counts of the points over those of the same points jittered by sigma (mean of n_null draws)"""
    r = np.arange(0, rmax + dr, dr)
    T = cKDTree(uv)
    c = np.diff(T.count_neighbors(T, r).astype(float))
    rng = np.random.default_rng(seed)
    cn = np.zeros(len(r) - 1)
    for _ in range(n_null):
        J = cKDTree(uv + rng.normal(0, sigma, uv.shape))
        cn += np.diff(J.count_neighbors(J, r).astype(float))
    return 0.5 * (r[1:] + r[:-1]), c / np.maximum(cn / n_null, 1)


def lattice_stats(uv):
    """regularity numbers of a 2D point pattern (interior points only for the Voronoi / Delaunay ones)"""
    uv = np.asarray(uv, float)
    nn = cKDTree(uv).query(uv, k=2)[0][:, 1]
    vor = Voronoi(uv)
    lim = 4.0 * np.median(nn)
    area = np.full(len(uv), np.nan)
    for i, rg in enumerate(vor.point_region):
        reg = vor.regions[rg]
        if not reg or -1 in reg:
            continue
        V = vor.vertices[reg]
        if np.abs(V - uv[i]).max() > lim:
            continue
        x, y = V[:, 0], V[:, 1]
        area[i] = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    inner = ~np.isnan(area)
    tri = Delaunay(uv)
    deg = np.zeros(len(uv), int)
    ed = np.unique(np.sort(np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]]), axis=1), axis=0)
    np.add.at(deg, ed[:, 0], 1)
    np.add.at(deg, ed[:, 1], 1)
    a = area[inner]
    sp = float(np.sqrt(np.median(a) / (np.sqrt(3) / 2))) if len(a) else np.nan
    return dict(n=len(uv), interior=int(inner.sum()), spacing_um=sp, nn_median_um=float(np.median(nn)),
                nn_regularity=float(nn.mean() / nn.std()), area_cv=float(a.std() / a.mean()) if len(a) else np.nan,
                six_neighbours=float((deg[inner] == 6).mean()) if inner.any() else np.nan,
                area_um2=float(np.median(a)) if len(a) else np.nan)


def ruler(seed=0, n=34):
    """the same numbers for hexagonal lattices (spacing 1) with Gaussian jitter, and for random points"""
    rng = np.random.default_rng(seed)
    p, q = np.meshgrid(np.arange(n), np.arange(n))
    Hx = np.c_[(p + 0.5 * q).ravel(), (np.sqrt(3) / 2 * q).ravel()]
    rows = []
    for j in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        rows.append(dict(pattern=f"hexagonal lattice, jitter {j:.2f} of the spacing", **lattice_stats(Hx + rng.normal(0, j, Hx.shape))))
    rows.append(dict(pattern="random points", **lattice_stats(rng.uniform(0, n, (n * n, 2)))))
    return pd.DataFrame(rows)[["pattern", "nn_regularity", "area_cv", "six_neighbours"]]


def mean_shift(uv, h):
    from sklearn.cluster import MeanShift
    lab = MeanShift(bandwidth=h, bin_seeding=True, min_bin_freq=2, cluster_all=True).fit(uv).labels_
    n = np.bincount(lab)
    keep = np.where(n >= MIN_SITES)[0]
    cen = np.array([uv[lab == k].mean(axis=0) for k in keep]) if len(keep) else np.zeros((0, 2))
    relab = np.full(n.shape, -1)
    relab[keep] = np.arange(len(keep))
    return cen, relab[lab], n[keep]


def register(cen, anchors_uv, spacing):
    """anchors (column cells) against terminal centres on one chart"""
    if not len(anchors_uv) or not len(cen):
        return {}
    ta, tc = cKDTree(anchors_uv), cKDTree(cen)
    d_c, j = ta.query(cen)
    d_a, i = tc.query(anchors_uv)
    inside = d_c <= spacing
    per = np.bincount(j[inside], minlength=len(anchors_uv))
    covered = d_a <= spacing
    return dict(anchors=len(anchors_uv), anchors_in_field=int(covered.sum()), terminals_in_field=int(inside.sum()),
                per_anchor_0=float((per[covered] == 0).mean()), per_anchor_1=float((per[covered] == 1).mean()),
                per_anchor_2plus=float((per[covered] >= 2).mean()),
                anchor_to_terminal_um=float(np.median(d_a[covered])))


# ------------------------------------------------------------------ the lattice test
def disp_map(U, n_null=4, seed=0):
    """smoothed 2D map of pair displacements of the points U over that of jittered copies; (map, bin centres)"""
    from scipy.ndimage import gaussian_filter
    bins = np.arange(-RMAX, RMAX + BIN, BIN)

    def disp(V):
        pr = cKDTree(V).query_pairs(RMAX * 1.4143, output_type="ndarray")
        D = V[pr[:, 0]] - V[pr[:, 1]]
        D = np.vstack([D, -D])
        return np.histogram2d(D[:, 0], D[:, 1], bins=[bins, bins])[0]

    rng = np.random.default_rng(seed)
    H0 = sum(disp(U + rng.normal(0, SIGMA, U.shape)) for _ in range(n_null)) / n_null
    g2 = gaussian_filter(disp(U), 1.0) / np.maximum(gaussian_filter(H0, 1.0), 1e-9)
    return g2, 0.5 * (bins[1:] + bins[:-1])


def lattice_vectors(g2, cx):
    """the three strongest peak pairs of a displacement map inside RING: dict(contrast, closure, lengths, angles)"""
    from scipy.ndimage import maximum_filter
    gx, gy = np.meshgrid(cx, cx, indexing="ij")
    rr = np.hypot(gx, gy)
    ring = (rr >= RING[0]) & (rr <= RING[1])
    half = ring & ((gy > 0) | ((gy == 0) & (gx > 0)))          # the map is point-symmetric: one of each pair
    pk = half & (g2 == maximum_filter(g2, size=5))              # local maxima over 2.5 um
    idx = np.argwhere(pk)
    if len(idx) < 3:
        return None
    idx = idx[np.argsort(-g2[pk])][:3]
    V = np.c_[gx[idx[:, 0], idx[:, 1]], gy[idx[:, 0], idx[:, 1]]]
    V = V[np.argsort(np.arctan2(V[:, 1], V[:, 0]))]             # by angle, 0..180 deg
    ln = np.linalg.norm(V, axis=1)
    return dict(contrast=float(g2[idx[:, 0], idx[:, 1]].mean() / np.median(g2[ring])),
                closure=float(np.linalg.norm(V[0] - V[1] + V[2]) / ln.mean()),
                len1=float(ln.min()), len2=float(np.median(ln)), len3=float(ln.max()),
                ang1=float(np.degrees(np.arctan2(V[0, 1], V[0, 0]))), ang2=float(np.degrees(np.arctan2(V[1, 1], V[1, 0]))),
                ang3=float(np.degrees(np.arctan2(V[2, 1], V[2, 0]))))


def lattice_test(uv, lab, spacing, min_sites=400, seed=0):
    """patches over the chart: lattice vectors of the sites, and of the control (every terminal - mean-shift
    cluster - moved by a random vector, sd half a spacing: clumps without a lattice). Returns (patch table, the
    displacement map of the patch nearest the chart's centre, its bin centres)"""
    rng = np.random.default_rng(seed)
    k = int(lab.max()) + 2
    shift = rng.normal(0, 0.5 * spacing, (k, 2))
    ctrl = uv + shift[lab]                                    # label -1 (no terminal) moves as one group: few sites
    c0 = np.median(uv, axis=0)
    rows, best = [], None
    if max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1])) > 2000:  # no neuropil sheet is that wide: the chart is broken
        raise ValueError(f"chart extent {np.ptp(uv, axis=0).round(0)} um: not a sheet")
    for cu in np.arange(uv[:, 0].min() + PATCH, uv[:, 0].max() - PATCH + 1, STEP):
        for cv in np.arange(uv[:, 1].min() + PATCH, uv[:, 1].max() - PATCH + 1, STEP):
            m = (np.abs(uv[:, 0] - cu) < PATCH) & (np.abs(uv[:, 1] - cv) < PATCH)
            if m.sum() < min_sites:
                continue
            occ = np.unique(np.floor((uv[m] - [cu - PATCH, cv - PATCH]) / 5.0).astype(int), axis=0)
            fill = len(occ) / (2 * PATCH / 5.0) ** 2
            if fill < FILL:                                    # the patch is not filled: an edge or a hole
                continue
            g2, cx = disp_map(uv[m])
            a = lattice_vectors(g2, cx)
            mc = (np.abs(ctrl[:, 0] - cu) < PATCH) & (np.abs(ctrl[:, 1] - cv) < PATCH)
            b = lattice_vectors(*disp_map(ctrl[mc])) if mc.sum() >= min_sites else None
            if a is None:
                continue
            rows.append(dict(u=cu, v=cv, sites=int(m.sum()), fill=fill, **a,
                             ctrl_contrast=b["contrast"] if b else np.nan, ctrl_closure=b["closure"] if b else np.nan))
            dc = np.hypot(cu - c0[0], cv - c0[1])
            if best is None or dc < best[0]:
                best = (dc, g2, cx, (cu, cv))
    return pd.DataFrame(rows), (best[1:] if best else None)


def lattice_line(T):
    if not len(T):
        return "   lattice test: no filled patch", {}
    ok, okc = T.closure < 0.25, T.ctrl_closure < 0.25
    s = dict(patches=len(T), fill=float(T.fill.median()), contrast=float(T.contrast.median()), ctrl_contrast=float(T.ctrl_contrast.median()),
             closure=float(T.closure.median()), ctrl_closure=float(T.ctrl_closure.median()),
             lattice_patches=float(ok.mean()), ctrl_lattice_patches=float(okc.mean()),
             vec_short_um=float(T.len1[ok].median()) if ok.any() else np.nan,
             vec_long_um=float(T.len3[ok].median()) if ok.any() else np.nan)
    return (f"   lattice test, {len(T)} patches of {2 * PATCH:.0f} um (5 um cells with sites: {s['fill']:.0%}): peak contrast {s['contrast']:.2f} (control "
            f"{s['ctrl_contrast']:.2f}); closure {s['closure']:.2f} (control {s['ctrl_closure']:.2f}); patches with a "
            f"closed vector triple (< 0.25): {s['lattice_patches']:.0%} (control {s['ctrl_lattice_patches']:.0%}); in "
            f"those, lattice vectors {s['vec_short_um']:.1f} to {s['vec_long_um']:.1f} um"), s


# ------------------------------------------------------------------ one neuropil of one cell
def analyse(name, P_sheet, kind, out, h=H, anchors3=None, subsets=None, fm=None, verbose=print):
    """P_sheet = the cell's sites on the sheet (3D um); subsets = {label: mask over the sites} tested as well;
    fm = the sheet's chart when it is built on other points. Returns (summary rows, sites table, centres table,
    g(r), central displacement map, anchors uv, patch table)"""
    ok = core(P_sheet)
    fm, uv_all, on = chart(P_sheet[ok], fm)
    keep = np.where(ok)[0][on]
    P, uv, kd = P_sheet[keep], uv_all[on], np.asarray(kind)[keep]
    verbose(f"\n== {name}: {len(P):,} sites on the chart ({len(P_sheet) - len(P):,} strays / off the chart dropped); "
            f"extent {np.ptp(uv[:, 0]):.0f} x {np.ptp(uv[:, 1]):.0f} um")
    r, g = pair_corr(uv)
    w = (r > 1.0) & (r < 6.0)
    i0 = int(np.argmin(g[w])) + int(np.where(w)[0][0])
    later = (r > r[i0]) & (r < 14.0)
    i1 = int(np.argmax(g[later])) + int(np.where(later)[0][0])
    verbose(f"   g(r): lowest {g[i0]:.2f} at {r[i0]:.2f} um, then highest {g[i1]:.2f} at {r[i1]:.2f} um")
    cen, lab, n = mean_shift(uv, h)
    st = lattice_stats(cen)
    verbose(f"   display terminals (bandwidth {h} um): {len(cen)}, spacing {st['spacing_um']:.2f} um, regularity "
            f"{st['nn_regularity']:.1f}, area CV {st['area_cv']:.2f}, six neighbours {st['six_neighbours']:.0%}")
    T, central = lattice_test(uv, lab, st["spacing_um"])
    line, ls = lattice_line(T)
    verbose(line)
    T.to_csv(os.path.join(out, f"ct1_lattice_{name.replace(' ', '_')}.tsv"), sep="\t", index=False)
    rows = [dict(what=name, sites=len(P), g_min=float(g[i0]), g_min_um=float(r[i0]), g_peak=float(g[i1]),
                 g_peak_um=float(r[i1]), terminals=len(cen), **st, **ls)]
    for lb, mask in (subsets or {}).items():
        mm = mask(lab, kd) if callable(mask) else np.asarray(mask)[keep]  # callable: from the terminals and kinds
        if mm.sum() < 2000:
            continue
        Ts, _ = lattice_test(uv[mm], lab[mm], st["spacing_um"], min_sites=250)
        line, s2 = lattice_line(Ts)
        verbose(f"   {lb} ({mm.sum():,} sites):\n   " + line)
        rows.append(dict(what=f"{name}, {lb}", sites=int(mm.sum()), **s2))
    a_uv = np.zeros((0, 2))
    if anchors3 is not None and len(anchors3):
        near = fm.tree.query(anchors3)[0] <= 4.0 * np.median(fm.tree.query(fm.P, k=2)[0][:, 1])
        a_uv = fm.to_flat(anchors3[near])[0]
        a_uv = a_uv[np.isfinite(a_uv).all(axis=1) & (a_uv >= uv.min(axis=0)).all(axis=1) & (a_uv <= uv.max(axis=0)).all(axis=1)]
        if len(a_uv) > 30:
            sa = lattice_stats(a_uv)
            rg = register(cen, a_uv, st["spacing_um"])
            verbose(f"   column anchor cells on this chart: {len(a_uv)}, spacing {sa['spacing_um']:.2f} um, regularity "
                    f"{sa['nn_regularity']:.1f}, area CV {sa['area_cv']:.2f}, six neighbours {sa['six_neighbours']:.0%}; "
                    f"anchor to the nearest display terminal {rg['anchor_to_terminal_um']:.2f} um")
            rows[0].update({f"anchor_{k}": v for k, v in sa.items() if k in ("n", "spacing_um", "nn_regularity", "area_cv", "six_neighbours")})
    sites = pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "z": P[:, 2], "u": uv[:, 0], "v": uv[:, 1], "kind": kd, "terminal": lab})
    C3 = np.array([P[lab == k].mean(axis=0) for k in range(len(cen))]) if len(cen) else np.zeros((0, 3))
    cents = pd.DataFrame({"terminal": np.arange(len(cen)), "u": cen[:, 0], "v": cen[:, 1], "x": C3[:, 0], "y": C3[:, 1],
                          "z": C3[:, 2], "sites": n})
    sites.to_parquet(os.path.join(out, f"ct1_sites_{name.replace(' ', '_')}.parquet"), index=False)
    cents.to_csv(os.path.join(out, f"ct1_terminals_{name.replace(' ', '_')}.tsv"), sep="\t", index=False)
    return rows, sites, cents, (r, g), central, a_uv, T


def figure(panels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(panels)
    fig, ax = plt.subplots(n, 4, figsize=(34, 8.5 * n), squeeze=False)
    for k, (name, sites, cents, (r, g), central, a_uv, T) in enumerate(panels):
        c0 = np.array(central[2]) if central else np.array([np.median(sites.u), np.median(sites.v)])
        a = ax[k, 0]
        a.scatter(sites.u, sites.v, s=1, c="#999999", lw=0)
        if len(T):
            good = T.closure < 0.25
            a.scatter(T.u[good], T.v[good], s=260, marker="s", facecolors="none", edgecolors="#009E73", lw=2)
            a.scatter(T.u[~good], T.v[~good], s=260, marker="s", facecolors="none", edgecolors="#CC79A7", lw=2)
        a.plot(c0[0] + PATCH * np.array([-1, 1, 1, -1, -1]), c0[1] + PATCH * np.array([-1, -1, 1, 1, -1]), c="#0072B2", lw=2)
        a.set_aspect("equal")
        a.set_title(f"{name}\n{len(sites):,} synapse sites; patch centres: green = a lattice found, pink = none; um", fontsize=11)
        b = ax[k, 1]
        m = (np.abs(sites.u - c0[0]) < PATCH) & (np.abs(sites.v - c0[1]) < PATCH)
        b.scatter(sites.u[m], sites.v[m], s=10, c=np.where(sites.kind[m] == "out", "#56B4E9", "#999999"), lw=0)
        mc = (np.abs(cents.u - c0[0]) < PATCH) & (np.abs(cents.v - c0[1]) < PATCH)
        b.scatter(cents.u[mc], cents.v[mc], s=90, facecolors="none", edgecolors="#D55E00", lw=1.8)
        if len(a_uv):
            ma = (np.abs(a_uv[:, 0] - c0[0]) < PATCH) & (np.abs(a_uv[:, 1] - c0[1]) < PATCH)
            b.scatter(a_uv[ma, 0], a_uv[ma, 1], s=80, marker="+", c="#000000", lw=1.6)
        b.set_aspect("equal")
        b.set_xlim(c0[0] - PATCH, c0[0] + PATCH)
        b.set_ylim(c0[1] - PATCH, c0[1] + PATCH)
        b.set_title("the blue square: outputs light blue, inputs gray, display terminals orange rings"
                    + (",\ncolumn anchor cells black +" if len(a_uv) else ""), fontsize=11)
        c = ax[k, 2]
        if central:
            g2, cx = central[0], central[1]
            im = c.imshow(g2.T, origin="lower", extent=[-RMAX, RMAX, -RMAX, RMAX], cmap="cividis", vmin=0.6, vmax=1.8)
            plt.colorbar(im, ax=c, shrink=0.7, label="pairs relative to jittered sites")
        c.set_title("the lattice test in that square: displacements between pairs of sites (um).\n"
                    "A lattice = a ring of separate bright spots around the centre", fontsize=11)
        e = ax[k, 3]
        e.plot(r, g, c="#0072B2", lw=2)
        e.axhline(1, c="#999999", lw=1)
        e.set_ylim(0, 2.5)
        e.set_xlabel("distance between two sites on the sheet (um)")
        e.set_title("ring average over the whole sheet, g(r)", fontsize=11)
    fig.suptitle(title, fontsize=17)
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    plt.savefig(path, dpi=55)
    plt.close(fig)


def finish(d, png, panels, rows, title):
    figure(panels, os.path.join(d, png), title)
    pd.DataFrame(rows).to_csv(os.path.join(d, "ct1_terminals_summary.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    print("\nruler for the display terminals' regularity numbers:")
    print(ruler().round(2).to_string(index=False))
    print(f"\nwritten {os.path.join(d, png)}, ct1_terminals_summary.tsv, ct1_lattice_*.tsv, ct1_terminals_*.tsv, ct1_sites_*.parquet")


# ------------------------------------------------------------------ Aedes
def aedes(run, h=H, cells=None):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    S = fr["sites"]
    F, L = fr["faces"]["ME"], fr["lo"]
    if not cells:  # the wide-field cells with thousands of sites in BOTH the medulla and the lobula: CT1, CT1-like
        n = S[S.reg.isin(["ME", "LO"])].groupby(["cell", "reg"]).size().unstack(fill_value=0)
        n = n[(n.ME >= 5000) & (n.LO >= 5000)]
        cells = list(n.assign(t=n.ME + n.LO).sort_values("t", ascending=False).index[:2])
    names = ["CT1", "CT1-like"]
    print(f"run {run}: wide-field cells with >= 5,000 sites in both the medulla and the lobula: "
          + ", ".join(f"{nm} {c}" for nm, c in zip(names, cells)))
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
    anchors = set(K.cell[K.anchor].astype("int64"))
    panels, rows = [], []
    # an output site is listed once per postsynaptic partner in the snapshot: keep each position once, so a site
    # counts as in the fly (one presynaptic site, however many partners)
    own = S[S.cell.isin(cells)]
    parts = [S[~S.cell.isin(cells)], own[own.kind == "in"]]
    for c in cells:
        o = own[(own.cell == c) & (own.kind == "out")]
        nn = cKDTree(o[X].to_numpy(float)).query(o[X].to_numpy(float), k=2)[0][:, 1]
        m = merge_close(o[X].to_numpy(float), MERGE)
        print(f"{c}: {len(o):,} output records, nearest other record < 0.1 um for {np.mean(nn < 0.1):.0%}, < {MERGE} um "
              f"for {np.mean(nn < MERGE):.0%} -> {m.sum():,} output sites (records within {MERGE} um merged)")
        parts.append(o[m])
    S = pd.concat(parts)
    T = fr["t45_in"]
    rng = np.random.default_rng(0)
    both = S[S.cell.isin(cells)]
    # ---- medulla: one sheet (the two cells' median depth) and one chart, built on the T4 dendrite inputs
    gm = both[(both.reg == "ME") & both.depth.notna()]
    d0 = float(gm.depth.median())
    Pm = slide(F, gm[X].to_numpy(float), d0)
    moved = np.linalg.norm(Pm - gm[X].to_numpy(float), axis=1)
    b = T[(T.reg == "ME") & (T.post_type == "T4")][X].to_numpy(float)
    b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
    Bm = slide(F, b, d0)
    fm_me = build_chart(Bm)
    # the Mi1-like anchors at the same depth: their proximal sites (depth >= 0.7), slid the same short way
    a = S[S.cell.isin(anchors) & (S.reg == "ME") & (S.depth >= 0.7)]
    Pa = slide(F, a[X].to_numpy(float), d0)
    a = a.assign(sx=Pa[:, 0], sy=Pa[:, 1], sz=Pa[:, 2])
    na = a.groupby("cell").size()
    A3 = a[a.cell.isin(na.index[na >= 5])].groupby("cell")[["sx", "sy", "sz"]].median().to_numpy(float)
    print(f"\nmedulla sheet at depth {d0:.2f} (the cells' sites: 5-95% {gm.depth.quantile(.05):.2f}-{gm.depth.quantile(.95):.2f}, "
          f"moved along the column axis by a median {np.median(moved):.1f} um, 95% {np.percentile(moved, 95):.1f}); chart on "
          f"{len(Bm):,} T4 dendrite inputs; Mi1-like anchors with >= 5 proximal sites: {len(A3)} of {len(anchors)}")
    # ---- lobula: the T5 dendrite layer's surface at the cells' median distance from it; chart on the T5 inputs
    gl = both[both.reg == "LO"]
    sg = L.signed(gl[X].to_numpy(float))
    s0 = float(np.median(sg))
    keep = np.abs(sg - s0) < 3 * L.scale  # the layer itself, not side branches
    gl, sg = gl[keep], sg[keep]
    Pl = to_layer(L, gl[X].to_numpy(float), s0)
    b = T[(T.reg == "LO") & (T.post_type == "T5")][X].to_numpy(float)
    b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
    Bl = to_layer(L, b, s0)
    fm_lo = build_chart(Bl)
    print(f"lobula sheet {s0:.1f} um from the middle of the T5 dendrite layer (the cells' sites: 5-95% "
          f"{np.percentile(sg, 5):.1f} to {np.percentile(sg, 95):.1f} um; layer thickness {L.scale:.1f} um); chart on "
          f"{len(Bl):,} T5 dendrite inputs")
    sets = [(nm, [c]) for nm, c in zip(names, cells)] + [("CT1 + CT1-like together", list(cells))]
    for reg, g, P, fm, B, layer, thin in (
            ("ME", gm, Pm, fm_me, Bm, "medulla (T4 dendrite layer)", np.abs(gm.depth.to_numpy(float) - d0) < 0.025),
            ("LO", gl, Pl, fm_lo, Bl, "lobula (T5 dendrite layer)", np.abs(sg - s0) < 1.5)):
        _, buv, bon = chart(B, fm)
        cell5 = lambda uv: {tuple(v) for v in np.floor(uv / 5.0).astype(int)}  # noqa: E731
        bc = pd.Series([tuple(v) for v in np.floor(buv[bon] / 5.0).astype(int)]).value_counts()
        layer_cells = set(bc.index[bc >= 5])   # 5 um squares of the chart that hold T4 / T5 dendrite inputs
        for nm, cs in sets:
            m = g.cell.isin(cs).to_numpy()
            res = analyse(f"{nm} {reg}", P[m], g.kind.to_numpy()[m], d, h=h, fm=fm, anchors3=A3 if reg == "ME" else None,
                          subsets={"thin slab only (within 2 um in depth)": thin[m],
                                   "outputs only": (g.kind.to_numpy()[m] == "out")})
            cov = len(cell5(res[1][["u", "v"]].to_numpy(float)) & layer_cells) / max(len(layer_cells), 1)
            print(f"   coverage: {cov:.0%} of the {len(layer_cells):,} 5 um squares of the {layer} hold a site of {nm}")
            res[0][0]["layer_coverage"] = cov
            rows += [dict(cell=" + ".join(str(c) for c in cs), **r_) for r_ in res[0]]
            panels.append((f"Aedes {nm}, {layer}; {cov:.0%} of the layer's 5 um squares hold a site",) + res[1:])
    finish(d, f"ct1_terminals_{run}.png", panels, rows,
           "Aedes CT1 and CT1-like: synapse sites on the flattened T4 / T5 dendrite layers")


# ------------------------------------------------------------------ fly
def fly_sites():
    d = run_dir("fly")
    p = os.path.join(d, "ct1_sites.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    from neuprint import NeuronCriteria as NC, fetch_synapses
    from faab.clients.neuprint import OPTIC_LOBE, client
    c = client(OPTIC_LOBE)
    t0 = time.time()
    s = fetch_synapses(NC(type="CT1"), client=c)
    S = pd.DataFrame({"cell": s.bodyId.to_numpy(), "kind": np.where(s.type.to_numpy() == "pre", "out", "in"),
                      "x": s.x.to_numpy() * 0.008, "y": s.y.to_numpy() * 0.008, "z": s.z.to_numpy() * 0.008,
                      "reg": s.roi.map({"ME(R)": "ME", "LO(R)": "LO", "LOP(R)": "LOP"}).fillna("").to_numpy()})
    S.to_parquet(p, index=False)
    print(f"fly CT1: {len(S):,} sites of {S.cell.nunique()} cell(s) fetched in {time.time() - t0:.0f} s -> {p}")
    return S


def thinned(shares=(0.6, 0.4, 0.25), seed=0):
    """power check for the Aedes result: the fly's sites with only a share of its display terminals kept (whole
    terminals removed at random, as when branches of the cell are missing), and half of the remaining sites dropped
    (the Aedes cells have about half the fly's sites per terminal). Would the test still see the fly's lattice?"""
    def make(share):
        def f(lab, kd):
            rng = np.random.default_rng(seed)
            keep_t = rng.random(int(lab.max()) + 2) < share
            return keep_t[lab] & (lab >= 0) & (rng.random(len(lab)) < 0.5)
        return f
    return {f"thinned: {s:.0%} of the terminals kept, half of their sites": make(s) for s in shares}


def fly(h=H):
    d = run_dir("fly")
    S = fly_sites()
    n = S.groupby(["cell", "reg"]).size().unstack(fill_value=0)
    c = n.ME.idxmax()
    faces = FT.fly_faces()
    F = faces["ME"]
    cc = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    cs = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    mi1 = cs[cs.cell.isin(cc[cc.type == "Mi1"].id)]
    panels, rows = [], []
    g = S[(S.cell == c) & (S.reg == "ME")]
    dep = F.depth(g[X].to_numpy(float))[0]
    d0 = float(np.median(dep))
    print(f"\nfly CT1 {c}: medulla sites {len(g):,} at depth {d0:.2f} (5-95%: {np.percentile(dep, 5):.2f}-"
          f"{np.percentile(dep, 95):.2f})")
    P = slide(F, g[X].to_numpy(float), d0)
    a = mi1[F.depth(mi1[X].to_numpy(float))[0] >= 0.7]
    Pa = slide(F, a[X].to_numpy(float), d0)
    a = a.assign(sx=Pa[:, 0], sy=Pa[:, 1], sz=Pa[:, 2])
    na = a.groupby("cell").size()
    A3 = a[a.cell.isin(na.index[na >= 5])].groupby("cell")[["sx", "sy", "sz"]].median().to_numpy(float)
    res = analyse("fly CT1 ME", P, g.kind.to_numpy(), d, h=h, anchors3=A3,
                  subsets={"outputs only": (g.kind.to_numpy() == "out"), **thinned()})
    rows += [dict(cell=c, **r_) for r_ in res[0]]
    panels.append((f"fly CT1 {c}, medulla (M10)",) + res[1:])
    g = S[(S.cell == c) & (S.reg == "LO")]
    M = np.load(os.path.join(d, "mesh_LO.npz"))
    L = FT.LayerFrame(g[X].to_numpy(float), M["v"])
    sg = L.signed(g[X].to_numpy(float))
    keep = np.abs(sg - np.median(sg)) < 3 * L.scale
    print(f"\nfly CT1 {c}: lobula sites {len(g):,}; own layer thickness {L.scale:.1f} um; kept {keep.mean():.0%}")
    res = analyse("fly CT1 LO", to_layer(L, g[X].to_numpy(float)[keep]), g.kind.to_numpy()[keep], d, h=h,
                  subsets={"outputs only": (g.kind.to_numpy()[keep] == "out"), **thinned()})
    rows += [dict(cell=c, **r_) for r_ in res[0]]
    panels.append((f"fly CT1 {c}, lobula (Lo1)",) + res[1:])
    finish(d, "ct1_terminals_fly.png", panels, rows, "Fly CT1 (optic-lobe v1.1): synapse sites on the flattened M10 / Lo1 layers")


if __name__ == "__main__":
    a = sys.argv[1:]
    hh = float(a[a.index("--h") + 1]) if "--h" in a else H
    if a and a[0] == "fly":
        fly(hh)
    elif len(a) >= 2 and a[0] == "aedes":
        aedes(a[1], hh)
    else:
        sys.exit(__doc__)
