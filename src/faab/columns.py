"""Medulla column map (David 2026-12-06, #1 of the motion-literature plan): a hexagonal grid of columns built from one
anchor cell per column, as the fly maps are (Mi1 pins in Zhao 2025, 10.1038/s41586-025-09276-5; several columnar types
in Nern 2025, 10.1038/s41586-025-08746-0). Network-free and species-agnostic: the fly's published grid is the test
(scratch/motion/columns_build.py fly).

  pins      each anchor cell -> a path through the neuropil: its trimmed PCA line, read where it crosses each depth
            slice (DEPTHS, normalized depth); the path at the reference depth is the pin point
  grow      hex coordinates (p, q) by region growing over the pin points: from a seed whose basis (b1, b2) is taken
            from its real neighbours (the lattice is stretched, so not from an ideal hexagon), a pin whose offset is
            within TOL of a lattice step to one of the six neighbours gets the stepped coordinates, best fits first;
            each new pin's basis is carried over and refitted to its assigned neighbours, so the grid follows
            curvature and slow changes of spacing. When growth stops, empty sites with >= 4 assigned neighbours
            (interior holes) become virtual columns (predicted paths) and growth goes on from them. (Second-ring
            steps, ring2=True, let the grid slip on the fly test - 52% instead of 99% exact - and are off.)
            Two pins claiming one site: the better fit keeps it, the other stays off the grid (reported)
  assign    any 3D point -> the column whose path passes nearest in the point's own depth slice, with fractional
            hex coordinates from that column's local basis in that slice; farther than MAX_COL spacings = off the map

Hex convention: axial coordinates; the six neighbours of (p, q) are (p+-1, q), (p, q+-1), (p+1, q-1), (p-1, q+1)."""
import heapq

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RING1 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
RING2 = [(2, 0), (-2, 0), (0, 2), (0, -2), (2, -2), (-2, 2), (1, 1), (-1, -1), (2, -1), (-2, 1), (1, -2), (-1, 2)]
DEPTHS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
REF = 4           # index of the reference depth (0.5) in DEPTHS
TOL = 0.36        # of the local spacing: how far a pin may sit from a lattice step
MAX_COL = 1.0     # of the spacing: a point farther than this from every column path is off the map
MIN_SLICE = 4     # sites in a depth slice for that slice's centre


def _depth_on_line(c, a, faces, span=(-90.0, 90.0), step=0.5):
    t = np.arange(span[0], span[1] + step, step)
    L = c + np.outer(t, a)
    return L, faces.depth(L)[0]


def pin_path(P, faces, depths=DEPTHS, trim=2.5):
    """(knots [K, 3], axis, n sites, lateral rms around the line) of one cell's sites P (um), or None. The path is the
    cell's trimmed PCA line (sites beyond `trim` robust SDs of the line dropped once), read where it crosses each
    depth. (2026-12-07: per-slice medians of the sites were tried for curved paths and were too noisy as pin points -
    an Mi1 arbor is wide in M5 - so the grid would not grow; the line through all sites is precise.)"""
    P = np.asarray(P, float)
    keep = np.ones(len(P), bool)
    for _ in range(2):
        c = np.median(P[keep], axis=0)
        w, U = np.linalg.eigh(np.cov((P[keep] - c).T))
        a = U[:, -1]
        lat = (P - c) - np.outer((P - c) @ a, a)
        dl_ = np.linalg.norm(lat, axis=1)
        s = 1.4826 * np.median(dl_[keep]) + 1e-9
        keep = dl_ <= max(trim * s, 1e-6)
        if keep.sum() < 5:
            keep = np.ones(len(P), bool)
            break
    n = faces.normal(c[None])[0]
    if a @ n < 0:
        a = -a
    L, dl = _depth_on_line(c, a, faces)
    K = np.full((len(depths), 3), np.nan)
    for k, dk in enumerate(depths):
        j = np.where(np.diff(np.sign(dl - dk)) != 0)[0]
        if len(j):
            j = j[np.argmin(np.abs(j - len(L) // 2))]
            f = (dk - dl[j]) / (dl[j + 1] - dl[j] + 1e-12)
            K[k] = L[j] + f * (L[j + 1] - L[j])
    if not np.isfinite(K[REF, 0]):
        return None
    return K, a, len(P), float(np.sqrt((dl_[keep] ** 2).mean()))


def make_pins(sites, faces, min_sites=15):
    """sites: DataFrame cell, x, y, z (um). -> (pins DataFrame: cell, n, rx, ry, rz (path at the reference depth),
    ax, ay, az, lat_rms; knots array [n pins, K, 3])"""
    rows, knots = [], []
    for cell, g in sites.groupby("cell"):
        if len(g) < min_sites:
            continue
        r = pin_path(g[["x", "y", "z"]].to_numpy(float), faces)
        if r is None:
            continue
        K, a, n, rms = r
        rows.append(dict(cell=cell, n=n, rx=K[REF, 0], ry=K[REF, 1], rz=K[REF, 2], ax=a[0], ay=a[1], az=a[2], lat_rms=rms))
        knots.append(K)
    return pd.DataFrame(rows), (np.array(knots) if knots else np.zeros((0, len(DEPTHS), 3)))


def _proj(v, a):
    return v - np.outer(v @ a, a) if v.ndim == 2 else v - (v @ a) * a


def _seed_basis(i, R, A, nbrs):
    """(b1, b2) from the seed's real neighbours: b1 = the nearest, b2 = the neighbour 35-85 degrees from b1 that
    is nearest in length"""
    js = [j for j in nbrs[i] if j != i]
    V = _proj(R[js] - R[i], A[i])
    L = np.linalg.norm(V, axis=1)
    o = np.argsort(L)
    b1 = V[o[0]]
    best, b2 = None, None
    for k in o[1:8]:
        ang = np.degrees(np.arccos(np.clip(V[k] @ b1 / (L[k] * np.linalg.norm(b1) + 1e-12), -1, 1)))
        if 35 <= ang <= 85 and (best is None or L[k] < best):
            best, b2 = L[k], V[k]
    return (b1, b2) if b2 is not None else (None, None)


def grow(pins, knots, seed=None, tol=TOL, virtual=True, ring2=False, min_nb=4, verbose=print):
    """hex coordinates for the pins (and virtual columns where anchors are missing). Returns (grid DataFrame: the
    pins' columns + p, q, fit, b1*, b2*, virtual; knots [n grid rows, K, 3]; info). Pins left off the grid are in
    info['off'] (their cells)."""
    R = pins[["rx", "ry", "rz"]].to_numpy(float)
    A = pins[["ax", "ay", "az"]].to_numpy(float)
    K = np.array(knots, float)
    cells = list(pins.cell)
    n0 = len(R)
    s0 = float(np.median(cKDTree(R).query(R, k=2)[0][:, 1]))
    reach = 2.6 * s0

    R_l, A_l, K_l = [r for r in R], [a for a in A], [k for k in K]
    B1, B2, PQ, FIT, VIRT = {}, {}, {}, {}, {}
    taken = {}
    state = dict(tree=cKDTree(R), conflicts=0)

    def neighbours(i):
        return [j for j in state["tree"].query_ball_point(R_l[i], reach) if j != i]

    if seed is None:
        nb = cKDTree(R).query_ball_point(R, 1.75 * s0)
        mid = np.linalg.norm(R - np.median(R, axis=0), axis=1)
        score = np.array([min(len(x) - 1, 6) for x in nb]) - 3.0 * mid / (mid.max() + 1e-9)
        for cand in np.argsort(-score)[:50]:
            b1, b2 = _seed_basis(cand, R, A, nb)
            if b1 is not None:
                seed = int(cand)
                break
    else:
        nb = cKDTree(R).query_ball_point(R, 1.75 * s0)
        b1, b2 = _seed_basis(seed, R, A, nb)
        if b1 is None:
            raise ValueError("no usable basis at this seed")
    B1[seed], B2[seed], PQ[seed], FIT[seed], VIRT[seed] = b1, b2, (0, 0), 0.0, False
    taken[(0, 0)] = seed
    heap = []

    def push_from(i):
        b1, b2 = B1[i], B2[i]
        s_i = min(np.linalg.norm(b1), np.linalg.norm(b2))
        for j in neighbours(i):
            if j in PQ or j >= n0:
                continue
            v = _proj(R_l[j] - R_l[i], A_l[i])
            best, br, ring = None, np.inf, 1
            for rg, steps in (((1, RING1), (2, RING2)) if ring2 else ((1, RING1),)):
                for st in steps:
                    res = np.linalg.norm(v - (st[0] * b1 + st[1] * b2)) / s_i
                    if res < br:
                        best, br, ring = st, res, rg
            if br <= tol:
                heapq.heappush(heap, (br + 0.15 * (ring - 1), int(i), int(j), best))

    def refit(j):
        js = [k for k in neighbours(j) if k in PQ]
        if len(js) < 3:
            return
        Dm = np.array([PQ[k] for k in js], float) - np.array(PQ[j], float)
        ok = np.abs(Dm).max(axis=1) <= 2
        if ok.sum() < 3 or np.linalg.matrix_rank(Dm[ok]) < 2:
            return
        V = _proj(np.array([R_l[k] for k in js])[ok] - R_l[j], A_l[j])
        Bm, *_ = np.linalg.lstsq(Dm[ok], V, rcond=None)
        b1, b2 = Bm[0], Bm[1]
        l1, l2 = np.linalg.norm(b1), np.linalg.norm(b2)
        cos = b1 @ b2 / (l1 * l2 + 1e-12)
        o1, o2 = np.linalg.norm(B1[j]), np.linalg.norm(B2[j])
        if 0.7 * o1 < l1 < 1.4 * o1 and 0.7 * o2 < l2 < 1.4 * o2 and 0.0 < cos < 0.9:
            B1[j], B2[j] = 0.5 * (B1[j] + b1), 0.5 * (B2[j] + b2)

    def place(j, i, site, res):
        PQ[j], FIT[j] = site, res
        taken[site] = j
        for B in (B1, B2):
            b = _proj(B[i], A_l[j])
            B[j] = b * np.linalg.norm(B[i]) / (np.linalg.norm(b) + 1e-12)
        refit(j)
        push_from(j)

    def run_heap():
        while heap:
            res, i, j, st = heapq.heappop(heap)
            if j in PQ:
                continue
            site = (PQ[i][0] + st[0], PQ[i][1] + st[1])
            if site in taken:
                state["conflicts"] += 1
                continue
            VIRT[j] = False
            place(j, i, site, res)

    push_from(seed)
    run_heap()
    rounds = 0
    while virtual and rounds < 60:
        rounds += 1
        cand = {}
        for site, k in taken.items():
            for a, b in RING1:
                s2 = (site[0] + a, site[1] + b)
                if s2 not in taken:
                    cand.setdefault(s2, []).append((k, a, b))
        new = [(s2, src) for s2, src in cand.items() if len(src) >= min_nb]
        if not new:
            break
        added = []
        for s2, src in new:
            ks = [k for k, _, _ in src]
            pos = np.mean([R_l[k] + a * B1[k] + b * B2[k] for k, a, b in src], axis=0)
            ax = np.mean([A_l[k] for k in ks], axis=0)
            ax /= np.linalg.norm(ax)
            # the path: the neighbours' paths shifted by the same lattice step in every slice
            step_of = {(a, b): k for k, a, b in src}
            mids = [0.5 * (K_l[k] + K_l[step_of[(-a, -b)]]) for (a, b), k in step_of.items() if (-a, -b) in step_of]
            with np.errstate(all="ignore"):
                kn = np.nanmean(mids, axis=0) if mids else np.nanmean(
                    [K_l[k] + (a * B1[k] + b * B2[k]) for k, a, b in src], axis=0)
                if mids:  # slices the opposite pairs do not cover: the shifted neighbour paths
                    alt = np.nanmean([K_l[k] + (a * B1[k] + b * B2[k]) for k, a, b in src], axis=0)
                    kn = np.where(np.isfinite(kn), kn, alt)
            j = len(R_l)
            R_l.append(pos)
            A_l.append(ax)
            K_l.append(kn)
            cells.append(f"virtual_{s2[0]}_{s2[1]}")
            PQ[j], FIT[j], VIRT[j] = s2, np.nan, True
            taken[s2] = j
            B1[j] = np.mean([B1[k] for k in ks], axis=0)
            B2[j] = np.mean([B2[k] for k in ks], axis=0)
            added.append(j)
        state["tree"] = cKDTree(np.array(R_l))
        n_before = sum(1 for j in PQ if j < n0)
        for j in added:
            push_from(j)
        run_heap()
        _ = n_before  # filling goes on until no empty site has min_nb neighbours (interior holes only)
    idx = sorted(PQ)
    # virtual columns must be supported by real pins nearby: keep those with >= 2 real pins in the first two rings
    real_sites = {PQ[j] for j in idx if not VIRT[j]}
    keep = []
    for j in idx:
        if not VIRT[j]:
            keep.append(j)
            continue
        p, q = PQ[j]
        if sum(((p + a, q + b) in real_sites) for a, b in RING1 + RING2) >= 4:
            keep.append(j)
    G = pd.DataFrame({"cell": [cells[j] for j in keep], "p": [PQ[j][0] for j in keep], "q": [PQ[j][1] for j in keep],
                      "fit": [FIT[j] for j in keep], "virtual": [VIRT[j] for j in keep]})
    Rk, Ak = np.array([R_l[j] for j in keep]), np.array([A_l[j] for j in keep])
    G[["rx", "ry", "rz"]], G[["ax", "ay", "az"]] = Rk, Ak
    G[["b1x", "b1y", "b1z"]] = np.array([B1[j] for j in keep])
    G[["b2x", "b2y", "b2z"]] = np.array([B2[j] for j in keep])
    meta = pins.set_index("cell")[["n", "lat_rms"]]
    G = G.join(meta, on="cell")
    Kg = np.array([K_l[j] for j in keep])
    off = [cells[j] for j in range(n0) if j not in PQ]
    info = dict(n_pins=n0, n_on_grid=int((~G.virtual).sum()), n_virtual=int(G.virtual.sum()),
                conflicts=state["conflicts"], spacing_nn=s0, off=off, seed=str(cells[seed]))
    verbose(f"grid: {info['n_on_grid']} of {n0} pins on the grid, {info['n_virtual']} virtual columns, "
            f"{state['conflicts']} site conflicts, nearest-neighbour spacing {s0:.2f} um")
    return G, Kg, info


def grow_best(pins, knots, tries=12, verbose=print, **kw):
    """grow() from several seeds (the most regular neighbourhoods, spread over the map) and keep the grid that
    places the most pins: one seed can stall where its own neighbourhood is irregular"""
    R = pins[["rx", "ry", "rz"]].to_numpy(float)
    s0 = float(np.median(cKDTree(R).query(R, k=2)[0][:, 1]))
    nb = cKDTree(R).query_ball_point(R, 1.75 * s0)
    mid = np.linalg.norm(R - np.median(R, axis=0), axis=1)
    score = np.array([min(len(x) - 1, 6) for x in nb]) - 3.0 * mid / (mid.max() + 1e-9)
    order, seeds = np.argsort(-score), []
    for c in order:
        if all(np.linalg.norm(R[c] - R[s]) > 4 * s0 for s in seeds):
            seeds.append(int(c))
        if len(seeds) >= tries:
            break
    best = None
    for s in seeds:
        try:
            g, k, info = grow(pins, knots, seed=s, verbose=lambda *_: None, **kw)
        except Exception:
            continue
        if best is None or info["n_on_grid"] > best[2]["n_on_grid"]:
            best = (g, k, info)
        if info["n_on_grid"] >= 0.9 * len(pins):
            break
    g, k, info = best
    verbose(f"grid: {info['n_on_grid']} of {len(pins)} pins on the grid, {info['n_virtual']} virtual columns, "
            f"{info['conflicts']} site conflicts, nearest-neighbour spacing {info['spacing_nn']:.2f} um "
            f"(best of {len(seeds)} seeds tried in order)")
    return g, k, info


class ColumnMap:
    """assign points to the columns of a grown grid (grid DataFrame + knots [n, K, 3])"""

    def __init__(self, grid, knots, faces, depths=DEPTHS):
        self.G = grid.reset_index(drop=True)
        self.K = np.array(knots, float)
        self.faces, self.depths = faces, np.asarray(depths)
        self.A = self.G[["ax", "ay", "az"]].to_numpy(float)
        self.pq = self.G[["p", "q"]].to_numpy(float)
        site = {(int(p), int(q)): k for k, (p, q) in enumerate(self.pq)}
        n, nk = len(self.G), len(self.depths)
        B1r, B2r = self.G[["b1x", "b1y", "b1z"]].to_numpy(float), self.G[["b2x", "b2y", "b2z"]].to_numpy(float)
        # per slice: each column's basis from its neighbours' paths in that slice (fallback: the reference basis)
        self.B1, self.B2 = np.zeros((nk, n, 3)), np.zeros((nk, n, 3))
        for k in range(nk):
            for i, (p, q) in enumerate(self.pq.astype(int)):
                for B, Br, st in ((self.B1, B1r, (1, 0)), (self.B2, B2r, (0, 1))):
                    v = []
                    a, b = site.get((p + st[0], q + st[1])), site.get((p - st[0], q - st[1]))
                    if a is not None and np.isfinite(self.K[a, k, 0]) and np.isfinite(self.K[i, k, 0]):
                        v.append(self.K[a, k] - self.K[i, k])
                    if b is not None and np.isfinite(self.K[b, k, 0]) and np.isfinite(self.K[i, k, 0]):
                        v.append(self.K[i, k] - self.K[b, k])
                    B[k, i] = np.mean(v, axis=0) if v else Br[i]
        self.trees, self.valid = [], []
        for k in range(nk):
            ok = np.where(np.isfinite(self.K[:, k, 0]))[0]
            self.valid.append(ok)
            self.trees.append(cKDTree(self.K[ok, k]) if len(ok) else None)
        self.spacing = float(np.median(0.5 * (np.linalg.norm(B1r, axis=1) + np.linalg.norm(B2r, axis=1))))

    def assign(self, P, max_col=MAX_COL, depth=None):
        """per point: column index into the grid (-1 = off the map), its (p, q), fractional (pf, qf), and the
        distance to the column path in local spacings"""
        P = np.asarray(P, float).reshape(-1, 3)
        n = len(P)
        col, dist = np.full(n, -1), np.full(n, np.nan)
        frac, pq = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
        if not n:
            return col, pq, frac, dist
        d = self.faces.depth(P)[0] if depth is None else np.asarray(depth, float)
        step = self.depths[1] - self.depths[0]
        kk = np.clip(np.rint((d - self.depths[0]) / step).astype(int), 0, len(self.depths) - 1)
        for k in np.unique(kk):
            m = np.where(kk == k)[0]
            if self.trees[k] is None:
                continue
            dd, j = self.trees[k].query(P[m])
            best = self.valid[k][j]
            v = P[m] - self.K[best, k]
            v = v - (v * self.A[best]).sum(1)[:, None] * self.A[best]
            b1, b2 = self.B1[k, best], self.B2[k, best]
            s_loc = 0.5 * (np.linalg.norm(b1, axis=1) + np.linalg.norm(b2, axis=1))
            dl = np.linalg.norm(v, axis=1) / s_loc
            g11, g12, g22 = (b1 * b1).sum(1), (b1 * b2).sum(1), (b2 * b2).sum(1)
            r1, r2 = (v * b1).sum(1), (v * b2).sum(1)
            det = g11 * g22 - g12 ** 2 + 1e-12
            a, b = (r1 * g22 - r2 * g12) / det, (r2 * g11 - r1 * g12) / det
            ok = dl <= max_col
            dist[m] = dl
            col[m[ok]] = best[ok]
            pq[m[ok]] = self.pq[best[ok]]
            frac[m[ok]] = self.pq[best[ok]] + np.c_[a[ok], b[ok]]
        return col, pq, frac, dist


class FlatMap:
    """a flat 2D chart of a curved sheet of anchor points (2026-12-07, for the Aedes medulla: its Mi1-like anchor
    cells are about one per column in number but too irregular for hexagonal addresses - Voronoi-area CV 0.34 against
    0.14 for the fly's Mi1 - so positions are kept continuous). Isomap of the anchors (geodesic distances over the
    neighbour graph, so the chart keeps distances along the sheet, um); any other point ON the sheet is carried over
    by the affine map fitted to its k nearest anchors. `spacing` = the side of the hexagon whose area is the median
    Voronoi area of the anchors: the unit 'one column'."""

    def __init__(self, P, n_neighbors=8, uv=None):
        self.P = np.asarray(P, float)
        if uv is None:
            from sklearn.manifold import Isomap
            uv = Isomap(n_neighbors=n_neighbors, n_components=2).fit_transform(self.P)
        self.uv = np.asarray(uv, float)
        self.tree = cKDTree(self.P)
        self.area = self._voronoi_areas()
        self.spacing = float(np.sqrt(np.nanmedian(self.area) / (np.sqrt(3) / 2)))

    def _voronoi_areas(self):
        from scipy.spatial import Voronoi
        vor = Voronoi(self.uv)
        lim = 4.0 * np.median(cKDTree(self.uv).query(self.uv, k=2)[0][:, 1])
        out = np.full(len(self.uv), np.nan)
        for i, r in enumerate(vor.point_region):
            reg = vor.regions[r]
            if not reg or -1 in reg:
                continue
            V = vor.vertices[reg]
            if np.abs(V - self.uv[i]).max() > lim:
                continue
            x, y = V[:, 0], V[:, 1]
            out[i] = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        return out

    def isometry(self, reach=3.0):
        """ratio flat distance / 3D distance for anchor pairs: (median, 5%, 95%) for pairs closer than `reach`
        spacings, and the same for pairs 8-12 spacings apart (there the 3D chord is shorter than the path along a
        curved sheet, so a ratio a little above 1 is expected)"""
        out = []
        for lo, hi in ((0.0, reach), (8.0, 12.0)):
            pr = self.tree.query_pairs(hi * self.spacing, output_type="ndarray")
            d3 = np.linalg.norm(self.P[pr[:, 0]] - self.P[pr[:, 1]], axis=1)
            m = d3 >= lo * self.spacing
            r = np.linalg.norm(self.uv[pr[m, 0]] - self.uv[pr[m, 1]], axis=1) / d3[m]
            out.append((float(np.median(r)), float(np.percentile(r, 5)), float(np.percentile(r, 95))))
        return out

    def to_flat(self, Q, k=8):
        """(uv [n, 2], index of the nearest anchor, distance to it in spacings) for points Q on the sheet"""
        Q = np.asarray(Q, float).reshape(-1, 3)
        dd, idx = self.tree.query(Q, k=k)
        out = np.zeros((len(Q), 2))
        for i in range(len(Q)):
            A3, A2 = self.P[idx[i]], self.uv[idx[i]]
            c3, c2 = A3.mean(0), A2.mean(0)
            M, *_ = np.linalg.lstsq(A3 - c3, A2 - c2, rcond=None)
            out[i] = c2 + (Q[i] - c3) @ M
        return out, idx[:, 0], dd[:, 0] / self.spacing

    def linear(self, Q, k=8):
        """per point Q on the sheet: the 3x2 matrix M that carries a small 3D displacement d there to the chart
        (d @ M), from the affine fit to its k nearest anchors - for mapping DIRECTIONS (a dendrite's branch axis)"""
        Q = np.asarray(Q, float).reshape(-1, 3)
        _, idx = self.tree.query(Q, k=k)
        out = np.zeros((len(Q), 3, 2))
        for i in range(len(Q)):
            A3, A2 = self.P[idx[i]], self.uv[idx[i]]
            out[i], *_ = np.linalg.lstsq(A3 - A3.mean(0), A2 - A2.mean(0), rcond=None)
        return out

    def tangents(self, k=8):
        """per anchor: the 3D unit vectors along +u and +v (to draw a flat direction back in the volume)"""
        _, idx = self.tree.query(self.P, k=k)
        Tu, Tv = np.zeros((len(self.P), 3)), np.zeros((len(self.P), 3))
        for i in range(len(self.P)):
            A3, A2 = self.P[idx[i]] - self.P[idx[i]].mean(0), self.uv[idx[i]] - self.uv[idx[i]].mean(0)
            M, *_ = np.linalg.lstsq(A2, A3, rcond=None)
            Tu[i], Tv[i] = M[0] / np.linalg.norm(M[0]), M[1] / np.linalg.norm(M[1])
        return Tu, Tv


def hex_to_xy(p, q):
    """axial hex coordinates -> planar unit-spacing coordinates (b1 along x, b2 at 60 degrees)"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return p + 0.5 * q, (np.sqrt(3) / 2.0) * q


def integer_map(pq, hx):
    """best integer affine map pq -> hx (both n x 2 integer arrays): least squares, rounded; returns (M 2x2, t 2,
    fraction of rows mapped exactly)"""
    pq, hx = np.asarray(pq, float), np.asarray(hx, float)
    Xd = np.c_[pq, np.ones(len(pq))]
    W, *_ = np.linalg.lstsq(Xd, hx, rcond=None)
    M = np.rint(W[:2].T)
    t = np.rint(np.median(hx - pq @ M.T, axis=0))
    exact = float((pq @ M.T + t == hx).all(axis=1).mean())
    return M, t, exact


def save(path, grid, knots):
    grid.to_csv(path, sep="\t", index=False)
    np.save(path.replace(".tsv", "_knots.npy"), knots)


def load(path, faces):
    return ColumnMap(pd.read_csv(path, sep="\t"), np.load(path.replace(".tsv", "_knots.npy")), faces)
