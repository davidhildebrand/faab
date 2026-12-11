"""Columns from MAIN TRUNKS, not arbors: cross-sections of the medulla ACROSS the column axis.
(David 2026-12-10: the dendrite and terminal branches in Aedes are not strictly tiled into columns like the fly's
Mi1, "but that doesn't necessarily mean there isn't a columnar organization ... a main trunk/backbone-based approach";
"It can be 'one fascicle per column' and that is already informative. Go ahead with the trunk-based cross-section
test." The earlier tests, columns_assign.py, used ARBOR positions = medians of synapse sites.)

fetch    One patch SIZE x SIZE um around the PR group 1 home column. Thin slabs (THICK um) perpendicular to the local
         column axis (features.AxisFrame) at the depths DEPTHS (0 = distal face, 1 = proximal face). The column axis
         is ~40 deg off every dataset axis there, so a slab is cut obliquely: every storage chunk (256 x 256 x 64
         voxels at 32 x 32 x 45 nm) that the slab crosses is read once from cloud storage and masked to the slab. Per
         supervoxel: voxels, centroid and second moments in slab coordinates (p1, p2 in the plane, h along the
         axis), and which supervoxels touch (within and across chunks). Supervoxels of >= MIN_SV voxels are named
         with batched read-only get_roots calls at the run's checkpoint (50,000 per call, 5 s apart; on an error
         wait 180 s, one retry, then stop), so the roots match the run's cells and shape clusters.
profiles Per slab: a profile = the touching supervoxels of one root (a cell can cross a slab more than once).
         Area, centroid, in-plane elongation and how much of the slab's thickness it spans. A TRUNK-like profile
         spans the slab and is compact in the plane (a fiber running along the columns); a tangential process is
         long in the plane.
fly_fetch  The fly reference: neuPrint skeletons (optic-lobe:v1.1) of every cell of the column test set (Mi1 + 9
         types with a published column) within FLY_R um of a central Mi1 -> figures/motion/fly/trunk_skels.pkl.
The tests and the figure are in trunks_test.py (aedes RUN | bundles RUN | fly | page RUN).
RESULTS 2026-12-10 (40 um patch at the PR group 1 home column; 5 slabs, 10 get_roots calls in all; fly: 522
skeletons). Depth 0.45-0.55 holds the fewest synapses (1.5% of the candidate cells' medulla sites per 0.05), as the
fly's M7 does. There a typed cell crosses as ONE compact profile (0.16-0.33 um2). But only a third of all profiles
that cross one slab are found again 3 um deeper: most are arbor branches, so 'trunk' needs following (trunks_test).
- Same group: the trunks of c02, the Mi1-like cells, c04 (and c06, borderline) keep apart: regularity 2.7 against
  1.7-1.9 by chance; same-group pairs within 0.3 column spacings 0.2-0.3 x chance (fly types: 0.07-0.1 x, regularity
  3.2-6.9; the fly with 15-30% of labels wrong and 25% of cells missing: 2.2-2.5). So each of these groups tiles.
- Different groups: not in register (nearest trunk of another group 0.95 x chance, 1-2 of 56 pairs closer; fly
  0.80 x, 32 of 56; the degraded fly 0.91-0.93, 9-12 of 56). c03 and c04 AVOID each other (1.5-1.7 x): one mosaic.
- No bundles at mid-depth in either species: the fly's trunks sit a median 3.2 um (0.44 spacings) from their own
  column's Mi1 trunk; the Aedes through-trunks show no bundle scale. Trunks wander: 1.5 um sideways per 6 um
  (fly 0.9), and 52% of a trunk's 6 nearest neighbours are kept (fly 77%).
- Distal face (depth 0.10): the lamina axons (L1-L5, R7) DO run in tight bundles (a trunk 0.9 um from its bundle's
  centre): 32 bundles of >= 3 trunks, nearest bundle 4.9 um, regularity 5.3 (chance 1.8), spacing 6.1 um, 25 of 36
  with at most one of each type. The medulla cells' own neurites are not yet with the bundles at that depth.
ARTIFACT: profiles crossing one slab show a strong ~11.5 um pattern along the slab's own axes (storage / supervoxel
chunk faces; pieces under MIN_SV voxels are not named). Leave those directions out (periodic(skip=(0, 90))).
STACK (2026-12-10, David: "Go ahead with the stack of slabs to follow the bundles ... just make sure CAVE is queried
slowly"): fetch RUN stack reads the 19 depths of STACK (0.02 to 0.75, 2-3.5 um apart); get_roots calls are CAVE_GAP
= 15 s apart (23 calls for the 14 new slabs). The analysis is trunks_stack.py.
Writes figures/motion/<run>/trunks.pkl (the cutouts, cached), trunks_profiles.tsv.
Usage: trunks.py fetch RUN [DEPTH ... | stack] | profiles RUN | fly_fetch"""
import json
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402

SIZE, THICK = 40.0, 1.0                 # um: side of the patch, thickness of a slab
DEPTHS = (0.50, 0.54, 0.46, 0.10, 0.75)  # medulla depth of the slabs (0.45-0.55 = the layer with the fewest synapses)
REF = 0.50                              # the slab whose centre and axis define the patch
STACK = (0.02, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70, 0.75)
MIN_SV = 100                            # voxels of a supervoxel in a slab to be named (~0.005 um3)
CAVE_GAP = 15.0                         # s between get_roots calls (David 2026-12-10: "make sure CAVE is queried slowly")
VOXVOL = 0.032 * 0.032 * 0.045
X = ["x", "y", "z"]


def patch(F):
    """(centre um at depth REF, unit column axis a toward proximal, in-plane unit vectors e1, e2)"""
    from faab.partners import home_column as HC
    o = HC.load()[0]["ME_R"][0]
    c = F.slide(np.asarray(o, float)[None], REF)[0]
    a = F.normal(c[None])[0]
    e1 = np.cross(a, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return c, a, e1, e2


def pairs_of(A, B):
    """unique unordered pairs of different non-zero labels facing each other in the arrays A, B: (lo, hi, n)"""
    m = (A != B) & (A != 0) & (B != 0)
    if not m.any():
        return np.zeros((0, 3), np.int64)
    lo, hi = np.minimum(A[m], B[m]).astype(np.int64), np.maximum(A[m], B[m]).astype(np.int64)
    g = pd.DataFrame({"a": lo, "b": hi}).groupby(["a", "b"]).size().reset_index(name="n")
    return g.to_numpy(np.int64)


def read_slab(vol, res, off, cs, c, a, e1, e2, s):
    """one oblique slab: centre c + s a, normal a. Returns dict(sv, stat [n, p1, p2, h, p1p1, p2p2, p1p2, hh sums],
    pairs [a, b, faces], chunks read, share of background)"""
    um = res / 1000.0
    cen = c + s * a
    corners = np.array([cen + i * SIZE / 2 * e1 + j * SIZE / 2 * e2 + k * THICK / 2 * a for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    k0 = np.floor((corners.min(axis=0) / um - off) / cs).astype(int)
    k1 = np.floor((corners.max(axis=0) / um - off) / cs).astype(int)
    half = cs * um / 2
    reach = lambda v: float(np.abs(v) @ half)                 # noqa: E731  half-extent of a chunk along v
    todo = []
    for i in range(k0[0], k1[0] + 1):
        for j in range(k0[1], k1[1] + 1):
            for k in range(k0[2], k1[2] + 1):
                mid = (off + (np.array([i, j, k]) + 0.5) * cs) * um - c
                if abs(mid @ a - s) <= THICK / 2 + reach(a) and abs(mid @ e1) <= SIZE / 2 + reach(e1) and abs(mid @ e2) <= SIZE / 2 + reach(e2):
                    todo.append((i, j, k))
    svs, stats, prs, edge, nz, nm = [], [], [], {}, 0, 0
    t0 = time.time()
    for q, (i, j, k) in enumerate(todo):
        lo = off + np.array([i, j, k]) * cs
        hi = lo + cs
        arr = None
        for attempt in range(3):
            try:
                arr = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).squeeze()
                break
            except Exception as e:
                print(f"    chunk {(i, j, k)} attempt {attempt + 1} failed: {str(e)[:80]}", flush=True)
                time.sleep(10)
        if arr is None:
            continue
        ax = [(lo[d] + np.arange(cs[d])) * um[d] - c[d] for d in range(3)]
        lin = lambda v: v[0] * ax[0][:, None, None] + v[1] * ax[1][None, :, None] + v[2] * ax[2][None, None, :]  # noqa: E731
        h, p1, p2 = lin(a) - s, lin(e1), lin(e2)
        inside = (np.abs(h) <= THICK / 2) & (np.abs(p1) <= SIZE / 2) & (np.abs(p2) <= SIZE / 2)
        if not inside.any():
            continue
        nm += int(inside.sum())
        L = np.where(inside, arr, 0)
        nz += int((inside & (arr == 0)).sum())
        m = L != 0
        lab, inv = np.unique(L[m], return_inverse=True)
        w = [None, p1[m], p2[m], h[m], p1[m] ** 2, p2[m] ** 2, p1[m] * p2[m], h[m] ** 2]
        st = np.stack([np.bincount(inv, weights=x, minlength=len(lab)) for x in w], axis=1)
        svs.append(lab.astype(np.int64))
        stats.append(st)
        for d in range(3):
            sl = lambda i0, i1: tuple(slice(i0, i1) if z == d else slice(None) for z in range(3))  # noqa: E731
            prs.append(pairs_of(L[sl(0, cs[d] - 1)], L[sl(1, cs[d])]))
            edge[(i, j, k, d, 0)] = L[sl(0, 1)].copy()
            edge[(i, j, k, d, 1)] = L[sl(cs[d] - 1, cs[d])].copy()
        if q == 0 or (q + 1) % 20 == 0:
            print(f"    {q + 1} / {len(todo)} chunks ({time.time() - t0:.0f} s)", flush=True)
    for (i, j, k, d, side), A in edge.items():              # touching across chunk faces
        if side != 1:
            continue
        nb = [i, j, k]
        nb[d] += 1
        B = edge.get((nb[0], nb[1], nb[2], d, 0))
        if B is not None:
            prs.append(pairs_of(A, B))
    sv = np.concatenate(svs)
    S = pd.DataFrame(np.vstack(stats)).assign(sv=sv).groupby("sv").sum()
    P = pd.DataFrame(np.vstack(prs), columns=["a", "b", "n"]).groupby(["a", "b"]).n.sum().reset_index()
    return dict(sv=S.index.to_numpy(np.int64), stat=S.to_numpy(float), pairs=P.to_numpy(np.int64), chunks=len(todo),
                background=nz / max(nm, 1), s=float(s))


def slim(sl):
    """a slab with only the supervoxels that get a name (>= MIN_SV voxels) and the touching pairs among them (what
    profiles() uses; a third of the size)"""
    keep = sl["stat"][:, 0] >= MIN_SV
    sv, pr = sl["sv"][keep], sl["pairs"]
    pr = pr[np.isin(pr[:, 0], sv) & np.isin(pr[:, 1], sv)]
    return dict(sl, sv=sv, stat=sl["stat"][keep], pairs=pr)


def fetch(run, depths=DEPTHS):
    import caveclient
    from cloudvolume import CloudVolume
    import features as FT
    from faab import synsnap
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    p = os.path.join(d, "trunks.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {"slabs": {}, "sv2root": {}}
    fr = FT.load_aedes(run)
    F = fr["faces"]["ME"]
    if "centre" not in cache:
        c, a, e1, e2 = patch(F)
        cache.update(centre=c, a=a, e1=e1, e2=e2)
    c, a, e1, e2 = cache["centre"], cache["a"], cache["e1"], cache["e2"]
    tag = json.load(open(os.path.join(d, "meta.json")))["tag"]
    when = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None).tags().set_index("tag").loc[tag].timestamp.to_pydatetime()
    cache["tag"], cache["when"] = tag, when
    client = caveclient.CAVEclient(DATASTACK)
    vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                      fill_missing=True, bounded=False, mip=1)
    res = np.array(vol.resolution, float)
    off, cs = np.array(vol.meta.voxel_offset(1), int), np.array(vol.meta.chunk_size(1), int)
    print(f"patch centre um {c.round(1)} (depth {F.depth(c[None])[0][0]:.2f}), column axis {a.round(2)} "
          f"({np.degrees(np.arccos(np.abs(a).max())):.0f} deg off the nearest dataset axis); {SIZE:.0f} x {SIZE:.0f} x {THICK:.0f} um slabs; "
          f"roots asked at checkpoint {tag} ({when:%Y-%m-%d %H:%M} UTC)")
    for dep in depths:
        if dep in cache["slabs"]:
            continue
        s = float((F.slide(c[None], dep)[0] - c) @ a)
        t0 = time.time()
        print(f"  depth {dep:.2f}: slab {s:+.1f} um along the axis from the centre", flush=True)
        sl = read_slab(vol, res, off, cs, c, a, e1, e2, s)
        n_all = len(sl["sv"])
        sl = slim(sl)
        cache["slabs"][dep] = sl
        print(f"  depth {dep:.2f}: {sl['chunks']} chunks, {n_all:,} supervoxels ({len(sl['sv']):,} of >= {MIN_SV} voxels), "
              f"{len(sl['pairs']):,} touching pairs among those, background {sl['background']:.1%} ({time.time() - t0:.0f} s)", flush=True)
        pickle.dump(cache, open(p, "wb"))
    sv2root = cache["sv2root"]
    need = sorted({int(v) for sl in cache["slabs"].values() for v in sl["sv"][sl["stat"][:, 0] >= MIN_SV] if int(v) not in sv2root})
    print(f"  supervoxels to name: {len(need):,} ({-(-len(need) // 50000)} CAVE calls)", flush=True)
    t = time.time() - 10
    for i in range(0, len(need), 50000):
        chunk = np.array(need[i:i + 50000], dtype=np.int64)
        for attempt in (1, 2):
            t = throttle(t, CAVE_GAP)
            try:
                roots = np.asarray(client.chunkedgraph.get_roots(chunk, timestamp=when)).astype(np.int64)
                break
            except Exception as e:
                print(f"  get_roots attempt {attempt} failed: {str(e)[:100]}", flush=True)
                if attempt == 2:
                    pickle.dump(cache, open(p, "wb"))
                    sys.exit("CAVE did not answer twice: stopped (the cutouts are cached; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
        pickle.dump(cache, open(p, "wb"))
        print(f"    named {min(i + 50000, len(need)):,} / {len(need):,}", flush=True)
    print(f"  cached {p}")


def profiles(cache):
    """DataFrame, one row per profile: depth, root, piece (index within the root and slab), vox, area_um2, p1, p2, h
    (centroid in slab coordinates, um), x, y, z (um), major / minor (in-plane standard deviations along the profile's
    long and short axis, um), span (standard deviation along the axis / that of a profile filling the slab's
    thickness; ~1 = crosses the whole slab), pieces (profiles of that root in the slab)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c, a, e1, e2 = cache["centre"], cache["a"], cache["e1"], cache["e2"]
    out = []
    for dep, sl in cache["slabs"].items():
        keep = sl["stat"][:, 0] >= MIN_SV
        sv, st = sl["sv"][keep], sl["stat"][keep]
        rt = np.array([cache["sv2root"].get(int(v), 0) for v in sv], dtype=np.int64)
        ok = rt != 0
        sv, st, rt = sv[ok], st[ok], rt[ok]
        idx = pd.Series(np.arange(len(sv)), index=sv)
        pr = sl["pairs"]
        ia, ib = idx.reindex(pr[:, 0]).to_numpy(), idx.reindex(pr[:, 1]).to_numpy()
        m = ~np.isnan(ia) & ~np.isnan(ib)
        ia, ib = ia[m].astype(int), ib[m].astype(int)
        same = rt[ia] == rt[ib]
        G = coo_matrix((np.ones(same.sum()), (ia[same], ib[same])), shape=(len(sv), len(sv)))
        _, comp = connected_components(G, directed=False)
        S = pd.DataFrame(st, columns=["n", "s1", "s2", "sh", "s11", "s22", "s12", "shh"]).assign(comp=comp, root=rt).groupby("comp").agg(
            root=("root", "first"), n=("n", "sum"), s1=("s1", "sum"), s2=("s2", "sum"), sh=("sh", "sum"), s11=("s11", "sum"),
            s22=("s22", "sum"), s12=("s12", "sum"), shh=("shh", "sum"))
        n = S.n.to_numpy(float)
        p1, p2, h = S.s1 / n, S.s2 / n, S.sh / n
        v11, v22, v12 = S.s11 / n - p1 ** 2, S.s22 / n - p2 ** 2, S.s12 / n - p1 * p2
        tr_, det = v11 + v22, v11 * v22 - v12 ** 2
        disc = np.sqrt(np.maximum(tr_ ** 2 / 4 - det, 0))
        major, minor = np.sqrt(np.maximum(tr_ / 2 + disc, 0)), np.sqrt(np.maximum(tr_ / 2 - disc, 0))
        span = np.sqrt(np.maximum(S.shh / n - h ** 2, 0)) / (THICK / np.sqrt(12))
        xyz = c[None] + np.outer(p1, e1) + np.outer(p2, e2) + np.outer(h + sl["s"], a)
        P = pd.DataFrame(dict(depth=dep, root=S.root.to_numpy(), vox=n.astype(int), area_um2=n * VOXVOL / THICK, p1=p1.to_numpy(), p2=p2.to_numpy(),
                              h=h.to_numpy(), x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], major=major.to_numpy(), minor=minor.to_numpy(), span=span.to_numpy()))
        P = P.sort_values(["root", "vox"], ascending=[True, False])
        P["piece"] = P.groupby("root").cumcount()
        P["pieces"] = P.groupby("root").root.transform("size")
        out.append(P)
    return pd.concat(out, ignore_index=True)


def cmd_profiles(run):
    d = run_dir(run)
    cache = pickle.load(open(os.path.join(d, "trunks.pkl"), "rb"))
    P = profiles(cache)
    P.to_csv(os.path.join(d, "trunks_profiles.tsv"), sep="\t", index=False)
    for dep, g in P.groupby("depth"):
        print(f"depth {dep:.2f}: {len(g):,} profiles of {g.root.nunique():,} roots; area median {g.area_um2.median():.3f} um2; "
              f"crossing the slab (span >= 0.7) {(g.span >= 0.7).mean():.0%}; background {cache['slabs'][dep]['background']:.1%}")
    print(f"written trunks_profiles.tsv in {d}")


# ------------------------------------------------------------------ point-pattern helpers (tests: trunks_test.py)
TRUNK = dict(span=0.7, area=0.05)       # a trunk-like profile: crosses the slab, at least 0.25 um across


def pair_corr(Q, half, edges, n_rand=20000, seed=0):
    """pair correlation g(r) of the points Q (2D) in the square |p| <= half: pairs at each distance against uniform
    random points in the same square (1 = no structure, > 1 = more pairs than chance at that distance)"""
    from scipy.spatial import cKDTree
    R = np.random.default_rng(seed).uniform(-half, half, (n_rand, 2))
    dd = np.diff(cKDTree(Q).count_neighbors(cKDTree(Q), edges).astype(float))
    rr = np.diff(cKDTree(R).count_neighbors(cKDTree(R), edges).astype(float))
    return (dd / (len(Q) * (len(Q) - 1))) / (rr / (n_rand * (n_rand - 1)))


def periodic(Q, lam=np.arange(3.0, 12.01, 0.1), n_null=100, sigma=3.0, seed=0, w=None, skip=()):
    """the strongest periodic arrangement of the points over all directions and periods lam (um), against the same
    points jittered by sigma um. skip: directions (deg) left out with 6 deg on either side (the storage-chunk grid
    leaves a pattern along the slab's own axes). Returns (period, direction deg, strength, null 95%, share of null
    draws as strong, the strength map [direction, period])"""
    deg = np.arange(0, 180, 2.0)
    for s_ in skip:
        deg = deg[np.abs(((deg - s_ + 90) % 180) - 90) > 6]
    th = np.radians(deg)
    K = (2 * np.pi / lam)[None, :, None] * np.stack([np.cos(th), np.sin(th)], axis=1)[:, None, :]
    w = np.ones(len(Q)) if w is None else np.asarray(w, float)

    def power(V):
        ph = np.tensordot(K, V.T, axes=([2], [0]))
        return ((np.cos(ph) * w).sum(axis=2) ** 2 + (np.sin(ph) * w).sum(axis=2) ** 2) / (w ** 2).sum()

    S = power(Q)
    i, j = np.unravel_index(int(np.argmax(S)), S.shape)
    rng = np.random.default_rng(seed)
    nul = np.array([power(Q + rng.normal(0, sigma, Q.shape)).max() for _ in range(n_null)])
    return float(lam[j]), float(np.degrees(th[i])), float(S[i, j]), float(np.percentile(nul, 95)), float((nul >= S[i, j]).mean()), S


# ------------------------------------------------------------------ fly reference (skeletons, neuPrint)
FLY_R = 30.0      # um: cells whose home position is within this of the centre Mi1
FLY_NM = 0.008    # um per neuPrint voxel


def fly_homes():
    """(frame, DataFrame cell, type, hex1, hex2, x, y, z): home position of every cell of the fly column test set =
    median of its presynaptic medulla sites slid to depth 0.5 (as columns_assign.fly)"""
    import ct1_terminals as CT
    import features as FT
    d = run_dir("fly")
    F = FT.fly_faces()["ME"]
    cc = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    cs = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    P = CT.slide(F, cs[X].to_numpy(float), 0.5)
    cs = cs.assign(sx=P[:, 0], sy=P[:, 1], sz=P[:, 2])
    n = cs.groupby("cell").size()
    H = cs[cs.cell.isin(n.index[n >= 8])].groupby("cell")[["sx", "sy", "sz"]].median()
    H = H.join(cc.set_index("id")[["type", "hex1", "hex2"]], how="inner").reset_index(names="cell")
    return F, H.rename(columns={"sx": "x", "sy": "y", "sz": "z"})


def fly_fetch():
    """skeletons of every cell of the column test set (Mi1 + 9 types with a published column) around a central Mi1"""
    from fly_gather import PAUSE, nc
    d = run_dir("fly")
    p = os.path.join(d, "trunk_skels.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {"skel": {}}
    F, H = fly_homes()
    mi = H[H.type == "Mi1"]
    Pm = mi[X].to_numpy(float)
    c0 = Pm[int(np.argmin(np.linalg.norm(Pm - np.median(Pm, axis=0), axis=1)))]
    cache["centre"] = c0
    g = H[np.linalg.norm(H[X].to_numpy(float) - c0, axis=1) <= FLY_R]
    print(f"fly patch around um {c0.round(1)}: {len(g)} cells within {FLY_R:.0f} um: " + ", ".join(f"{k} {v}" for k, v in g.type.value_counts().items()))
    c = nc()
    todo = [int(i) for i in g.cell if int(i) not in cache["skel"]]
    for k, i in enumerate(todo):
        time.sleep(PAUSE)
        try:
            s = c.fetch_skeleton(i, format="pandas")
            cache["skel"][i] = pd.DataFrame({"node": s.rowId.to_numpy(), "parent": s.link.to_numpy(), "x": s.x.to_numpy() * FLY_NM,
                                             "y": s.y.to_numpy() * FLY_NM, "z": s.z.to_numpy() * FLY_NM, "radius": s.radius.to_numpy() * FLY_NM})
        except Exception as e:
            print(f"  skeleton {i} failed: {str(e)[:80]}", flush=True)
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            print(f"  skeletons {k + 1} / {len(todo)}", flush=True)
            pickle.dump(cache, open(p, "wb"))
    pickle.dump(cache, open(p, "wb"))
    print(f"  cached {p} ({len(cache['skel'])} skeletons)")


if __name__ == "__main__":
    a_ = sys.argv[1:]
    if a_ == ["fly_fetch"]:
        fly_fetch()
    elif len(a_) >= 2 and a_[0] == "fetch":
        fetch(a_[1], STACK if a_[2:] == ["stack"] else tuple(float(v) for v in a_[2:]) or DEPTHS)
    elif len(a_) == 2 and a_[0] == "profiles":
        cmd_profiles(a_[1])
    else:
        sys.exit(__doc__)
