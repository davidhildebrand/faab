"""One small patch of the second optic chiasm at full resolution: is a rib one row of columns?
(David 2026-12-10: "Go ahead with finer fiber paths for one small patch." Follow-up of chiasm_bundles.py, where the
L2-skeleton paths showed ribs ~3 rows wide and no gaps between rows.)

Instead of whole meshes: thin CROSS-SECTIONS of the segmentation through a dense spot of the crossing (as
faab.pr.bundles does for the photoreceptor bundles). A slab SIZE x SIZE x THICK um, thin along the dataset axis the
fibers run closest to, at PLANES offsets along the fibers, read at mip 1 (32 x 32 x 45 nm) from cloud storage; every
supervoxel's voxel count and centroid; supervoxels -> roots with ONE throttled CAVE call per 50,000 (read-only; on an
error: wait, one retry, then stop). Roots are asked at the time of the dendrite table (2026-11-24), so they match its
cells. This gives the profile of EVERY fiber in the slab, to ~30 nm, not only the T4 / T5 census.
Analysis (per type; positions are moved along the mean fiber direction onto the plane across the fibers):
  precision  how far the cached L2-skeleton path passes from the fiber's real profile (was the coarse path the limit?)
  order      the T4 / T5 fibers of the census: dendrite-base position (neuropil chart) against position in the
             section (affine fit, R2; the across-rib direction = the section direction along which the dendrite
             position changes fastest; the magnification)
  rows       along that direction: do the fibers sit at separate levels (a comb), and do the fibers of one level
             share a dendrite row? Separations of neighbouring fibers across the ribs; the lattice test of
             ct1_terminals.py on all axon-sized profiles
  lines      stripes(): the strongest periodic arrangement of the profiles over all directions and periods 0.6-5 um,
             against jittered points
CORRECTION 2026-12-10 (chiasm_wide.py, chiasm_fly.py): a 24 um patch at a DENSE SPOT sits inside ONE band. In a
60 um section the T4 / T5 fibers run in separate dense bands, each from a stripe of the map ~3 columns wide, the
bands in map order (the 'ribs' of chiasm_bundles.py were real). So read the results below as 'WITHIN a band the map
is continuous, with no single-row sheets', not as 'no ribs'. Also: the comb was looked for along the SQUEEZED
direction and the line test stopped at 5 um; the fly's sheets stack along the KEPT direction, ~10 um apart.
RESULTS 2026-12-10 (one 24 um patch each at a dense spot of the T5 and of the T4 crossing; 5 slabs, 3 CAVE calls
each). The chiasm there is a continuous, tightly packed field of thin fibers: 2,761 / 2,568 axon-sized profiles
(diameter ~0.31 um, nearest profile 0.22 um, 3.7-3.9 per um2), of which 190 / 151 are census T5 / T4 with a dendrite
base. NO ROWS: no levels across the ribs (peak / dip 1.00 T5, 1.09 T4; 0.99-1.00 for all profiles), no steps of
dendrite position, no line pattern at the row spacing expected in the section (2.3-2.5 um). The map is kept in BOTH
directions: the section position predicts the dendrite base with R2 0.52 / 0.80 (T5) and 0.78 / 0.87 (T4); the three
nearest fibers' dendrites are 3.5-3.7 um apart across and 2.9-3.0 um along (any two of the patch: ~12 um); the
neuropil is squeezed 1.7-2.1 x in one direction and ~1.2 x in the other. So 'one axis kept, the other dropped' and
the 'ribs' of chiasm_bundles.py were products of its distorted section chart and of the L2 paths, which pass a
median 0.9-1.2 um from the real profile (a quarter more than 2.3-2.8 um off). The T4 census fibers do bunch a little
(a pattern 4.4 um apart, as strong in 1% of jittered draws); T5 census fibers do not (46%).
ARTIFACT: all profiles together show a strong 4-5 um pattern at ~80 deg in both patches. That is the segmentation's
chunk grid (supervoxels are cut at chunk faces; pieces under 100 voxels are dropped), not anatomy.
USE: the position of a fiber in such a section is a 2D map coordinate good to ~3-4 um of neuropil (~0.7 column) for
ANY fiber that crosses, typed or not: 85-93% of the profiles are not census cells.
Writes figures/motion/<run>/chiasm_patch_<T4|T5>.pkl (the cutouts, cached), chiasm_patch_<T4|T5>.tsv (profiles),
chiasm_patch_<T4|T5>.png, chiasm_patch_summary.tsv.
Usage: chiasm_patch.py fetch RUN T5|T4 | analyze RUN T5|T4"""
import datetime
import glob
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
from faab.config import fig  # noqa: E402

SIZE, THICK = 24.0, 1.0                 # um: in-plane side of a slab, its thickness
PLANES = (-6.0, -3.0, 0.0, 3.0, 6.0)    # um along the fibers from the spot
ROOT_TIME = datetime.datetime(2026, 11, 24, 6, 13, tzinfo=datetime.timezone.utc)   # the dendrite table's roots
MIN_VOX = 300                           # voxels of a root in a slab to count as a profile (~0.014 um3)
AXON = (0.03, 1.5)                      # um2: cross-section area of an axon-sized profile
COLS = {"T4": 5.55, "T5": 5.0}          # um: one column on the dendrite layer's chart
ROWS = {k: v * np.sqrt(3) / 2 for k, v in COLS.items()}   # um between neighbouring rows of columns
X = ["x", "y", "z"]


def spot(C, typ):
    """(centre um, unit mean fiber direction) of a dense spot of the type's crossings (the 5% densest, not the
    single densest: that can be a knot)"""
    g = C[C.type == typ]
    M, Tn = g[["mx", "my", "mz"]].to_numpy(float), g[["tx", "ty", "tz"]].to_numpy(float)
    tr = cKDTree(M)
    n8 = np.array([len(x) for x in tr.query_ball_point(M, 8.0)])
    c = M[int(np.argsort(-n8)[len(n8) // 20])]
    t = Tn[tr.query_ball_point(c, 12.0)]
    t = t * np.sign(t @ t.mean(axis=0))[:, None]
    return c, t.mean(axis=0) / np.linalg.norm(t.mean(axis=0))


def fetch(run, typ):
    import caveclient
    from cloudvolume import CloudVolume
    from faab.clients.cave import DATASTACK, throttle
    from faab.pr.bundles import read_box
    d = run_dir(run)
    p = os.path.join(d, f"chiasm_patch_{typ}.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    C = pd.read_csv(os.path.join(d, "chiasm_cells.tsv"), sep="\t")
    c, tm = spot(C, typ)
    thin = int(np.argmax(np.abs(tm)))
    cache.update(centre=c, direction=tm, thin=thin)
    client = caveclient.CAVEclient(DATASTACK)
    vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                      fill_missing=True, bounded=False, mip=1)
    res = np.array(vol.resolution, float)
    half_um = np.full(3, SIZE / 2)
    half_um[thin] = THICK / 2
    half_vox = np.round(half_um * 1000.0 / res).astype(int)
    print(f"{typ}: spot at um {c.round(1)}, fibers along {tm.round(2)}; slabs thin in {'xyz'[thin]} "
          f"({np.degrees(np.arccos(abs(tm[thin]))):.0f} deg off a true cross-section), {2 * half_vox} voxels at {res.astype(int).tolist()} nm")
    boxes = cache.setdefault("boxes", {})
    for s in PLANES:
        if s in boxes:
            continue
        t0 = time.time()
        boxes[s] = read_box(vol, c + s * tm, half_vox, res)
        print(f"  plane {s:+.0f} um: {len(boxes[s]):,} supervoxels of >= 100 voxels ({time.time() - t0:.0f} s)", flush=True)
        pickle.dump(cache, open(p, "wb"))
    sv2root = cache.setdefault("sv2root", {})
    need = sorted({sv for b in boxes.values() for sv in b if sv not in sv2root})
    print(f"  supervoxels to name: {len(need):,}")
    t = time.time() - 10
    for i in range(0, len(need), 50000):
        chunk = np.array(need[i:i + 50000], dtype=np.int64)
        for attempt in (1, 2):
            t = throttle(t, 5.0)
            try:
                roots = np.asarray(client.chunkedgraph.get_roots(chunk, timestamp=ROOT_TIME)).astype(np.int64)
                break
            except Exception as e:
                print(f"  get_roots attempt {attempt} failed: {str(e)[:100]}", flush=True)
                if attempt == 2:
                    pickle.dump(cache, open(p, "wb"))
                    sys.exit("CAVE did not answer twice: stopped (the cutouts are cached; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
    pickle.dump(cache, open(p, "wb"))
    print(f"  cached {p}")


def profiles(cache):
    """DataFrame(plane, root, vox, x, y, z): every root's profile per slab (centroid um)"""
    rows = []
    for s, b in cache["boxes"].items():
        acc = {}
        for sv, (n, cm) in b.items():
            r = cache["sv2root"].get(sv, 0)
            if r:
                e = acc.setdefault(r, [0, np.zeros(3)])
                e[0] += n
                e[1] += n * np.array(cm)
        rows += [dict(plane=s, root=r, vox=n, x=sc[0] / n, y=sc[1] / n, z=sc[2] / n) for r, (n, sc) in acc.items() if n >= MIN_VOX]
    return pd.DataFrame(rows)


def stripes(P2, n_null=100, sigma=2.0, seed=0):
    """are the points arranged in parallel lines (rows of fibers seen end-on)? The strength of a periodic pattern
    |sum exp(i q.x)|^2 / N over every direction (2 deg steps) and every period 0.6-5 um; the strongest one, against
    the strongest of the same points jittered by sigma um (which removes lines up to ~2 sigma apart and keeps the
    coarse layout). Returns (period um, direction deg of the wave = across the lines, strength, the null's 95th
    percentile, share of null draws at least as strong)"""
    th = np.radians(np.arange(0, 180, 2.0))
    lam = np.arange(0.6, 5.01, 0.05)
    Q = (2 * np.pi / lam)[None, :, None] * np.stack([np.cos(th), np.sin(th)], axis=1)[:, None, :]   # [theta, lam, 2]

    def power(V):
        ph = np.tensordot(Q, V.T, axes=([2], [0]))          # [theta, lam, N]
        return (np.cos(ph).sum(axis=2) ** 2 + np.sin(ph).sum(axis=2) ** 2) / len(V)

    S = power(P2)
    i, j = np.unravel_index(int(np.argmax(S)), S.shape)
    rng = np.random.default_rng(seed)
    nul = np.array([power(P2 + rng.normal(0, sigma, P2.shape)).max() for _ in range(n_null)])
    return float(lam[j]), float(np.degrees(th[i])), float(S[i, j]), float(np.percentile(nul, 95)), float((nul >= S[i, j]).mean())


def analyze(run, typ):
    import ct1_terminals as CT
    import features as FT
    from chiasm_bundles import crossing
    from faab import ol_meshes
    d = run_dir(run)
    cache = pickle.load(open(os.path.join(d, f"chiasm_patch_{typ}.pkl"), "rb"))
    c, tm, thin = cache["centre"], cache["direction"], cache["thin"]
    P = profiles(cache)
    voxvol = 0.032 * 0.032 * 0.045
    P["area_um2"] = P.vox * voxvol / (THICK / abs(tm[thin]))      # volume in the slab / the fiber's length in it
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    D = D[D.base_x.notna()]
    known = D.set_index("root")
    P["type"] = P.root.map(known.type).fillna("")
    # across-fiber plane coordinates
    e1 = np.cross(tm, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(tm, e1)
    V = P[X].to_numpy(float) - c
    P["s"] = V @ tm
    P["p1"], P["p2"] = V @ e1, V @ e2
    n_planes = P.groupby("root").plane.nunique()
    print(f"{typ} patch: {len(P):,} profiles of {P.root.nunique():,} roots in {P.plane.nunique()} slabs; roots seen in >= 3 "
          f"slabs {int((n_planes >= 3).sum()):,}; census {typ} cells among them: {P[P.type == typ].root.nunique()} "
          f"(other census type: {P[(P.type != typ) & (P.type != '')].root.nunique()})")
    Z = P[P.plane == 0.0].copy()
    ax_ = Z[Z.area_um2.between(*AXON)]
    print(f"   central slab: {len(Z):,} profiles; axon-sized ({AXON[0]}-{AXON[1]} um2) {len(ax_):,}, median area "
          f"{ax_.area_um2.median():.3f} um2 (diameter ~{2 * np.sqrt(ax_.area_um2.median() / np.pi):.2f} um); larger: {int((Z.area_um2 > AXON[1]).sum())}")
    # ---- precision of the L2-skeleton paths
    sk = pickle.load(open(fig("t4t5_tab_skels.pkl"), "rb"))
    cells = Z[Z.type == typ].root.tolist()
    dev = []
    for r in cells:
        s = sk.get(str(r))
        if s is None:
            continue
        nd = s.nodes
        idx = pd.Series(np.arange(len(nd)), index=nd.node_id.to_numpy())
        par = np.where(nd.parent_id.to_numpy() >= 0, idx.reindex(nd.parent_id.to_numpy()).fillna(-1).to_numpy(), -1).astype(int)
        N = nd[X].to_numpy(float) / 1000.0
        reg = np.asarray(ol_meshes.assign(N, ["ME_R", "LO_R", "LOP_R"]), dtype=object)
        k = known.loc[r]
        cr = crossing(N, par, reg, np.array([k.base_x, k.base_y, k.base_z]), "ME_R" if typ == "T4" else "LO_R", "LOP_R")
        if cr is None:
            continue
        Q = cr[3]
        seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        cum = np.r_[0, np.cumsum(seg)]
        tt = np.arange(0, cum[-1], 0.1)
        fine = np.c_[[np.interp(tt, cum, Q[:, j]) for j in range(3)]].T
        z = Z[Z.root == r][X].to_numpy(float)[0]
        dev.append(float(np.linalg.norm(fine - z, axis=1).min()))
    dev = np.array(dev)
    print(f"   L2-skeleton path against the real profile ({len(dev)} {typ} fibers): the path passes a median {np.median(dev):.2f} um "
          f"from the profile's centre (75% {np.percentile(dev, 75):.2f}, 90% {np.percentile(dev, 90):.2f} um)")
    # ---- order: dendrite base on the neuropil chart against the section position
    fr = FT.load_aedes(run)
    F, L, T = fr["faces"]["ME"], fr["lo"], fr["t45_in"]
    reg = "ME" if typ == "T4" else "LO"
    rng = np.random.default_rng(0)
    b = T[(T.reg == reg) & (T.post_type == typ)][X].to_numpy(float)
    b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
    proj = (lambda Q_: CT.slide(F, Q_, 0.86)) if reg == "ME" else (lambda Q_: CT.to_layer(L, Q_, -1.5))
    fb = CT.build_chart(proj(b))
    g = Z[Z.type == typ].copy()
    base = known.loc[g.root, ["base_x", "base_y", "base_z"]].to_numpy(float)
    _, buv, on = CT.chart(proj(base), fb)
    g = g[on].assign(bu=buv[on, 0], bv=buv[on, 1], layer=known.loc[g.root[on], "layer"].to_numpy())
    S2, B = g[["p1", "p2"]].to_numpy(float), g[["bu", "bv"]].to_numpy(float)
    A_ = np.c_[S2, np.ones(len(S2))]
    W, *_ = np.linalg.lstsq(A_, B, rcond=None)              # section -> neuropil
    res = B - A_ @ W
    U_, sv_, Vt = np.linalg.svd(W[:2].T)                    # W[:2].T: 2x2 Jacobian d(base)/d(section)
    n2 = Vt[0]                                              # section direction of the fastest change of the base
    wdir = U_[:, 0]                                         # the neuropil direction that changes (across the stripes)
    a = B @ wdir                                            # dendrite coordinate across the stripes
    s_ = S2 @ n2                                            # fiber coordinate across the ribs
    along = S2 @ np.array([-n2[1], n2[0]])
    r2 = 1 - res.var(axis=0) / B.var(axis=0)
    ca = np.corrcoef(a, s_)[0, 1]
    print(f"   order ({len(g)} {typ} fibers with a dendrite base on the chart): section position predicts the dendrite base "
          f"with R2 {r2[0]:.2f} / {r2[1]:.2f}; magnification {sv_[0]:.2f} (across the ribs) and {sv_[1]:.2f} (along them) um of "
          f"neuropil per um of chiasm; dendrite coordinate vs across-rib position r = {ca:+.2f}; residual of the fit "
          f"{np.sqrt((res ** 2).sum(axis=1)).mean():.1f} um; the patch covers {np.ptp(a):.0f} um of neuropil across the stripes")
    # ---- rows: levels across the ribs
    def comb(v, label, top=6.0, step=0.1):
        dd = np.abs(v[:, None] - v[None, :])[np.triu_indices(len(v), 1)]
        h, ed = np.histogram(dd, bins=np.arange(0, top + step, step))
        from scipy.ndimage import gaussian_filter1d
        hs = gaussian_filter1d(h.astype(float), 1.5)
        ctr = 0.5 * (ed[1:] + ed[:-1])
        w0 = (ctr > 0.2) & (ctr < 3.0)
        i0 = int(np.argmin(hs[w0])) + int(np.where(w0)[0][0])
        lt = (ctr > ctr[i0]) & (ctr < top - 0.5)
        i1 = int(np.argmax(hs[lt])) + int(np.where(lt)[0][0])
        print(f"   {label}: separations across the ribs: fewest at {ctr[i0]:.2f} um, then most at {ctr[i1]:.2f} um (peak / dip "
              f"{hs[i1] / max(hs[i0], 1e-9):.2f}; 1 = no levels)")
        return ctr, h, hs, float(hs[i1] / max(hs[i0], 1e-9)), float(ctr[i1])

    cm_t = comb(s_, f"{typ} census fibers")
    allp = ax_[["p1", "p2"]].to_numpy(float)
    cm_a = comb(allp @ n2, "all axon-sized profiles")
    nn = cKDTree(allp).query(allp, k=2)[0][:, 1]
    nn_t = cKDTree(S2).query(S2, k=2)[0][:, 1]
    print(f"   packing: nearest axon-sized profile {np.median(nn):.2f} um (all), nearest {typ} census fiber {np.median(nn_t):.2f} um; "
          f"{len(allp) / SIZE ** 2 * abs(tm[thin]):.1f} axon-sized profiles per um2 across the fibers")
    # nearest neighbours in the section: are they dendrite neighbours across the stripes (same row) or along them?
    tr = cKDTree(S2)
    _, nb = tr.query(S2, k=min(4, len(S2)))
    da = np.abs(a[nb[:, 1:]] - a[:, None]).ravel()
    dp = np.abs((B @ np.array([-wdir[1], wdir[0]]))[nb[:, 1:]] - (B @ np.array([-wdir[1], wdir[0]]))[:, None]).ravel()
    rnd = np.abs(a[rng.integers(len(a), size=4000)] - a[rng.integers(len(a), size=4000)])
    print(f"   three nearest {typ} fibers in the section: their dendrites differ by a median {np.median(da):.1f} um across the "
          f"stripes and {np.median(dp):.1f} um along them (any two fibers of the patch: {np.median(rnd):.1f} um across)")
    st_t = stripes(S2, n_null=200)
    st_a = stripes(allp, n_null=60)
    for lbl, st in ((f"{typ} census fibers", st_t), ("all axon-sized profiles", st_a)):
        print(f"   parallel lines of fibers? {lbl}: strongest periodic pattern {st[0]:.2f} um apart, running across "
              f"{st[1]:.0f} deg, strength {st[2]:.1f} (jittered points: 95% below {st[3]:.1f}; as strong in {st[4]:.0%} of draws)")
    print(f"   (one row of columns would be {ROWS[typ] / sv_[0]:.1f} um from the next in this section, one column "
          f"{COLS[typ] / sv_[1]:.1f} um from the next along a row; the across-rib direction is {np.degrees(np.arctan2(n2[1], n2[0])) % 180:.0f} deg)")
    P.to_csv(os.path.join(d, f"chiasm_patch_{typ}.tsv"), sep="\t", index=False)
    # the census fibers in section coordinates rotated so that 'across' is the across-rib direction (chiasm_explain.py)
    g.assign(sec_across=s_, sec_along=along, den_across=a, den_along=B @ np.array([-wdir[1], wdir[0]])).to_csv(
        os.path.join(d, f"chiasm_patch_{typ}_census.tsv"), sep="\t", index=False)
    Z.assign(sec_across=Z[["p1", "p2"]].to_numpy(float) @ n2, sec_along=Z[["p1", "p2"]].to_numpy(float) @ np.array([-n2[1], n2[0]]))[
        ["root", "area_um2", "type", "sec_across", "sec_along"]].to_csv(os.path.join(d, f"chiasm_patch_{typ}_section.tsv"), sep="\t", index=False)
    summ = dict(type=typ, profiles=len(Z), axon_profiles=len(ax_), census_fibers=len(g), path_error_um=float(np.median(dev)) if len(dev) else np.nan,
                r2_a=float(r2[0]), r2_b=float(r2[1]), magnification_across=float(sv_[0]), magnification_along=float(sv_[1]),
                comb_census=cm_t[3], comb_census_peak_um=cm_t[4], comb_all=cm_a[3], comb_all_peak_um=cm_a[4],
                nearest_axon_um=float(np.median(nn)), nn_dendrite_across_um=float(np.median(da)), nn_dendrite_along_um=float(np.median(dp)),
                lines_census_um=st_t[0], lines_census_strength=st_t[2], lines_census_null95=st_t[3], lines_census_p=st_t[4],
                lines_all_um=st_a[0], lines_all_strength=st_a[2], lines_all_null95=st_a[3], lines_all_p=st_a[4])
    sp = os.path.join(d, "chiasm_patch_summary.tsv")
    old = pd.read_csv(sp, sep="\t") if os.path.exists(sp) else pd.DataFrame()
    pd.concat([old[old.type != typ] if len(old) else old, pd.DataFrame([summ])]).to_csv(sp, sep="\t", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(2, 2, figsize=(24, 22))
    for j, (col, nm) in enumerate(((a, "ACROSS the stripes"), (B @ np.array([-wdir[1], wdir[0]]), "ALONG the stripes"))):
        q = ax[0, j]
        q.scatter(Z.p1, Z.p2, s=np.clip(Z.area_um2 * 260, 4, 900), c="#dddddd", lw=0)
        sc = q.scatter(g.p1, g.p2, c=col, s=120, cmap="cividis", edgecolors="#000000", linewidths=0.6)
        plt.colorbar(sc, ax=q, shrink=0.7, label=f"dendrite position {nm} on the neuropil chart (um)")
        q.arrow(0, 0, 4 * n2[0], 4 * n2[1], color="#D55E00", width=0.12)
        q.set_aspect("equal")
        q.set_title(f"{typ}: cross-section of the chiasm, {SIZE:.0f} um wide. Gray = every profile (size = area); circles = "
                    f"census {typ} fibers,\ncolored by where the dendrite sits {nm}. Orange arrow = across the ribs", fontsize=12)
    q = ax[1, 0]
    q.scatter(s_, a, c="#0072B2", s=40)
    q.set_xlabel("fiber position across the ribs, in the chiasm (um)")
    q.set_ylabel("dendrite position across the stripes, on the neuropil (um)")
    q.set_title(f"{typ}: rows would show as steps (flat levels of dendrite position)", fontsize=12)
    q = ax[1, 1]
    q.plot(cm_a[0], cm_a[2] / cm_a[2].max(), c="#999999", lw=2, label="all axon-sized profiles")
    q.plot(cm_t[0], cm_t[2] / cm_t[2].max(), c="#0072B2", lw=2, label=f"census {typ} fibers")
    q.set_xlabel("separation of two fibers across the ribs (um)")
    q.set_ylabel("pairs (relative)")
    q.legend()
    q.set_title("levels across the ribs would give a dip and then a peak at the level spacing", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(d, f"chiasm_patch_{typ}.png"), dpi=55)
    print(f"   written chiasm_patch_{typ}.tsv, chiasm_patch_{typ}.png, chiasm_patch_summary.tsv in {d}")


if __name__ == "__main__":
    a_ = sys.argv[1:]
    if len(a_) == 3 and a_[0] == "fetch":
        fetch(a_[1], a_[2])
    elif len(a_) == 3 and a_[0] == "analyze":
        analyze(a_[1], a_[2])
    else:
        sys.exit(__doc__)
