"""Follow the distal bundles DOWN through the medulla: a stack of cross-sections of one patch, every ~3 um from the
distal face (depth 0.02) to depth 0.75 (trunks.py fetch RUN stack: 19 slabs).
(David 2026-12-10: "Go ahead with the stack of slabs to follow the bundles. Feel free to do even more... just make
sure CAVE is queried slowly.")

paths    STRAIGHTEN the stack: the common drift between neighbouring slabs (an affine map fitted on the segments with
         one slab-crossing profile in each) is chained to the slab at depth 0.50, so a fiber that runs with the
         columns keeps its position (u1, u2). Then per segment its TRUNK = the best path through the slabs: one
         profile per slab, chosen so that the path covers many slabs with small sideways steps (dynamic programming;
         a slab may be skipped). Linking nearest profiles slab to slab does not work in the arbor layers (only ~20%
         of the profiles are continued; a cell has many profiles there).
bundles  The distal bundles: trunks of the labeled lamina cells (L1-L5, R7), position = mean over the distal slabs,
         average-linkage clusters cut at the dip of their pair distances. Each bundle gets an AXIS through depth: at
         every slab the median position of the members that still have a trunk there; where fewer than MIN_MEMB are
         left the axis is carried on by the local flow (median step of the nearest trunks).
         Tests per slab: members left and how tightly they stay; for every other cell group the distance of its
         trunks to the nearest bundle axis against chance (as many trunks drawn from all trunks of that slab), and
         the bundles that hold exactly one trunk of the group within HALF a spacing against the same chance.
         Unlabeled fibers that travel with a bundle through the distal slabs, against the bundle axes moved aside.
wiring   Does a trunk's nearest bundle agree with the cell's WIRING (the bundle whose labeled lamina axons give the
         cell the most synapses; the run's synapse table)?
fly      The control: the same axis test on the fly, axes = the L1 + L2 axons of each column (cached skeletons).
RESULTS 2026-12-10 (one 40 um patch; 19 slabs; 4,259 paths, 1,336 trunks through >= 4 slabs, 0.9 um sideways a slab):
- The lamina axons run in tight bundles all the way: 34 bundles of >= 3 labeled axons, 6.2 um apart, an axon
  0.4-0.9 um from its bundle's axis at every depth. The types end in order: R7 by depth ~0.15, L1 and L2 by ~0.22,
  L3 by ~0.35, L4 by ~0.46, L5 by ~0.50 (the bundle's core below 0.25 is L4 + L5).
- The medulla cells' trunks (Mi1-like, c02, c03, c04, c06, c07) do NOT join the bundles at any depth: distance to
  the nearest axis = that of uniform random points (0.8-1.2 x). The FLY differs for part of its types: C3 0.3-0.6 x,
  Mi1 0.36-0.39 x at depth 0.30-0.35, Mi4 0.5 x, Mi9 0.7-0.8 x; Tm1 / Tm2 ~1 x as in Aedes. But in the fly the
  nearest lamina axis is a trunk's own published column for 85-100% at depth 0.20-0.35 (spacing 8 um, offset ~3 um).
- Position still carries the column: the wiring bundle is the bundle nearest to the trunk for 40-52% of Mi1-like /
  c02 / c04 cells (chance 3-5%), among the 3 nearest for 73-85%; the trunk runs 0.5-0.7 spacings from its wiring
  bundle's axis. The Mi1-like trunks sit on one side (2.5 um, the same direction, also where the axis is followed by
  its own axons); subtracting each group's mean offset lifts 'nearest = wiring' from 44% to 58% (leave-one-out).
  A cell takes only ~50-60% of its labeled lamina input from one bundle (3-6 bundles give some).
- No unlabeled fiber travels with a bundle beyond chance BY SEGMENT ID: unproofread axons are broken into pieces, so
  following by id cannot find the bundles' missing members.
LESSONS: nearest-profile linking fails in arbor layers (use the best path per segment); 'as many trunks drawn from
the pool' asks 'closer than the average trunk', not 'related to the axes' (use uniform random positions inside the
axes' hull); 'exactly one within half a spacing' mostly measures a group's own regularity, not registration.
Writes figures/motion/<run>/trunks_stack_paths.parquet (every trunk x slab), trunks_stack_profiles.parquet,
trunks_stack_frame.pkl, trunks_stack_axes.tsv (bundle x slab, with x, y, z um), trunks_stack_bundles.tsv,
trunks_stack_members.tsv, trunks_stack_depth.tsv, trunks_stack_groups.tsv, trunks_stack_cells.tsv (every typed
cell: its nearest bundle), trunks_stack_cotravel.tsv, trunks_stack_wiring.tsv, trunks_stack_wiring_groups.tsv,
trunks_stack.png, trunks_stack.html; figures/motion/fly/trunks_stack_groups.tsv.
link     a neuroglancer link of 7 neighbouring bundles with their axes (tmp/<run>_bundles_ng.txt; one read-only
         is_latest_roots call; short link via scripts/tools/ng_short_link.py).
Usage: trunks_stack.py paths RUN | bundles RUN | wiring RUN | fly | page RUN | link RUN"""
import base64
import os
import pickle
import sys

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trunks as TK  # noqa: E402
import trunks_test as TT  # noqa: E402
from common import run_dir  # noqa: E402

AREA = 0.05          # um2: smallest profile that can be part of a trunk
REWARD = 2.0         # um: a slab is worth adding to a path if it costs less sideways movement than this
STEP = 2.5           # um: largest sideways step per slab
GAP, MAXGAP = 1.0, 2  # cost (um) of a skipped slab; most slabs skipped in a row
THIN = 0.7           # cost (um) of a profile that does not cross its slab (span < 0.7)
MAXPROF = 800        # segments with more profiles than this (glia, wide tangential cells) get no trunk
MIN_SLABS = 2        # a path through at least this many slabs is kept (the lamina axons end within 3-5 slabs)
POOL = 4             # ... and through this many it counts as a TRUNK for the tests (the pool that chance is drawn from)
MIN_MEMB = 2         # members that must still be tracked for a bundle's axis to follow them
DISTAL = 0.18        # the distal slabs (depth <= this) define the bundles
REF = 0.50
HALF = 0.5           # of a bundle spacing: 'in the bundle's column'
LAMINA = TT.LAMINA
OKABE = TT.OKABE


def affine3(A, B):
    """3 x 3 matrix M with [b, 1] = M [a, 1]"""
    W = TT.affine_fit(A, B)
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = W[:2].T, W[2]
    return M


def best_path(k, u, pen):
    """profiles of one segment sorted by slab k, straightened positions u, per-profile cost pen: the chain of
    profiles (one per slab, slabs may be skipped) with the lowest cost = sideways movement + skipped slabs + pen -
    REWARD per slab. Returns the indices of the chain"""
    n = len(k)
    best = pen - REWARD
    prev = np.full(n, -1)
    for j in range(1, n):
        dk = k[j] - k[:j]
        ok = (dk >= 1) & (dk <= 1 + MAXGAP)
        if not ok.any():
            continue
        dist = np.linalg.norm(u[:j] - u[j], axis=1)
        ok &= dist <= STEP * dk
        if not ok.any():
            continue
        c = np.where(ok, best[:j] + dist + GAP * (dk - 1), np.inf)
        i = int(np.argmin(c))
        if c[i] < 0:                      # joining the chain is better than starting here
            best[j] = c[i] + pen[j] - REWARD
            prev[j] = i
    j = int(np.argmin(best))
    out = []
    while j >= 0:
        out.append(j)
        j = prev[j]
    return out[::-1]


def paths(run):
    d = run_dir(run)
    cache = pickle.load(open(os.path.join(d, "trunks.pkl"), "rb"))
    P = TK.profiles(cache)
    P = P[P.depth.isin(TK.STACK) & (P.area_um2 >= AREA)].copy()
    P["s"] = P.depth.map({k: v["s"] for k, v in cache["slabs"].items()})
    order = sorted(P.depth.unique(), key=lambda k: cache["slabs"][k]["s"])
    P["k"] = P.depth.map({dep: i for i, dep in enumerate(order)})
    P["group"] = P.root.map(TT.typed(d)).fillna("")
    k0 = order.index(REF)
    # ---- straighten: chain the affine drift between neighbouring slabs to the reference slab
    cross = P[P.span >= TK.TRUNK["span"]]
    one = {k: g.drop_duplicates("root", keep=False).set_index("root")[["p1", "p2"]] for k, g in cross.groupby("k")}
    M = {k0: np.eye(3)}
    for k in range(k0 - 1, -1, -1):
        ids = one[k].index.intersection(one[k + 1].index)
        M[k] = M[k + 1] @ affine3(one[k].loc[ids].to_numpy(float), one[k + 1].loc[ids].to_numpy(float))
    for k in range(k0 + 1, len(order)):
        ids = one[k].index.intersection(one[k - 1].index)
        M[k] = M[k - 1] @ affine3(one[k].loc[ids].to_numpy(float), one[k - 1].loc[ids].to_numpy(float))
    U = np.zeros((len(P), 2))
    kk = P.k.to_numpy()
    pp = np.c_[P[["p1", "p2"]].to_numpy(float), np.ones(len(P))]
    for k in M:
        m = kk == k
        U[m] = (pp[m] @ M[k].T)[:, :2]
    P["u1"], P["u2"] = U[:, 0], U[:, 1]
    sh = [float(np.linalg.norm(M[k][:2, 2])) for k in range(len(order))]
    print(f"Aedes run {run}: {len(order)} slabs, depth {order[0]} to {order[-1]} ({cache['slabs'][order[0]]['s']:+.1f} to {cache['slabs'][order[-1]]['s']:+.1f} um along the "
          f"column axis); {len(P):,} profiles of >= {AREA} um2 of {P.root.nunique():,} segments")
    print("   straightening: the patch centre moves sideways against the slab at depth 0.50 by (um, slab by slab): " + " ".join(f"{v:.1f}" for v in sh))
    # ---- per segment: the best path
    P = P.sort_values(["root", "k"]).reset_index(drop=True)
    P[["root", "group", "depth", "k", "s", "p1", "p2", "u1", "u2", "area_um2", "span", "major", "minor"]].to_parquet(os.path.join(d, "trunks_stack_profiles.parquet"), index=False)
    n_prof = P.groupby("root").k.transform("size").to_numpy()
    n_slab = P.groupby("root").k.transform("nunique").to_numpy()
    cand = (n_slab >= MIN_SLABS) & (n_prof <= MAXPROF)
    keep = np.zeros(len(P), bool)
    pen_all = np.where(P.span.to_numpy() >= TK.TRUNK["span"], 0.0, THIN)
    ka, ua = P.k.to_numpy(), P[["u1", "u2"]].to_numpy(float)
    idx = np.where(cand)[0]
    starts = np.r_[0, np.where(np.diff(P.root.to_numpy()[idx]) != 0)[0] + 1, len(idx)]
    for a, b in zip(starts[:-1], starts[1:]):
        ii = idx[a:b]
        ch = best_path(ka[ii], ua[ii], pen_all[ii].copy())
        if len(ch) >= MIN_SLABS:
            keep[ii[ch]] = True
    T = P[keep].copy()
    T["slabs"] = T.groupby("root").k.transform("size")
    T["k_lo"], T["k_hi"] = T.groupby("root").k.transform("min"), T.groupby("root").k.transform("max")
    T = T.sort_values(["root", "k"])
    du = T.groupby("root")[["u1", "u2"]].diff()
    dk = T.groupby("root").k.diff()
    T["step_um"] = np.hypot(du.u1, du.u2) / dk
    T.to_parquet(os.path.join(d, "trunks_stack_paths.parquet"), index=False)
    pickle.dump(dict(M=M, order=order, s=[cache["slabs"][k]["s"] for k in order], centre=cache["centre"], a=cache["a"], e1=cache["e1"], e2=cache["e2"]),
                open(os.path.join(d, "trunks_stack_frame.pkl"), "wb"))
    S = T.drop_duplicates("root")
    print(f"   segments with profiles in >= {MIN_SLABS} slabs: {int(P[cand].root.nunique()):,}; paths through >= {MIN_SLABS} slabs: {len(S):,}; TRUNKS (>= {POOL} slabs): "
          f"{int((S.slabs >= POOL).sum()):,}; sideways step per slab {T[T.slabs >= POOL].step_um.median():.2f} um (90%: {T[T.slabs >= POOL].step_um.quantile(0.9):.2f})")
    print("   trunks by slabs covered: " + ", ".join(f"{k}: {v:,}" for k, v in S.slabs.value_counts().sort_index().items()))
    print("   trunks present per slab: " + " ".join(f"{order[k]:.2f}:{v}" for k, v in T.k.value_counts().sort_index().items()))
    typed_all = P[P.group != ""].drop_duplicates("root").group.value_counts()
    print("   typed cells: in the stack / with a trunk; slabs covered (median); from depth to depth (median):")
    for g, s in S[S.group != ""].groupby("group"):
        if typed_all[g] >= 10:
            print(f"     {g:<9} {typed_all[g]:4d} / {len(s):4d}; {s.slabs.median():4.0f} slabs; {np.array(order)[int(s.k_lo.median())]:.2f} to {np.array(order)[int(s.k_hi.median())]:.2f}")
    return T


def load(run):
    d = run_dir(run)
    T = pd.read_parquet(os.path.join(d, "trunks_stack_paths.parquet"))
    fr = pickle.load(open(os.path.join(d, "trunks_stack_frame.pkl"), "rb"))
    return d, T, fr


def to_xyz(fr, k, U):
    """straightened positions U of slab k -> dataset um"""
    Mi = np.linalg.inv(fr["M"][k])
    p = (np.c_[U, np.ones(len(U))] @ Mi.T)[:, :2]
    return fr["centre"][None] + np.outer(p[:, 0], fr["e1"]) + np.outer(p[:, 1], fr["e2"]) + fr["s"][k] * fr["a"][None]


def flow(T, k_from, k_to, X0, n_near=12):
    """the local step of the trunks from slab k_from to k_to at the points X0 (median over the n_near nearest trunks
    that are in both slabs)"""
    A = T[T.k == k_from].set_index("root")[["u1", "u2"]]
    B = T[T.k == k_to].set_index("root")[["u1", "u2"]]
    ids = A.index.intersection(B.index)
    if len(ids) < n_near:
        return np.zeros_like(X0)
    a, b = A.loc[ids].to_numpy(float), B.loc[ids].to_numpy(float)
    _, j = cKDTree(a).query(X0, k=n_near)
    return np.median((b - a)[j], axis=1)


def in_hull(hull_pts, X0):
    """which of the points X0 lie inside the convex hull of hull_pts"""
    from scipy.spatial import Delaunay
    return Delaunay(hull_pts).find_simplex(X0) >= 0


def axes_test(q, x, sp, rng, pool=None, n_null=300):
    """points x against the axes q (both 2D, one slab), counted inside the convex hull of the axes only.
    Chance 1 (the main one): as many points at uniform random positions inside the hull (are the points related to
    the axes at all?). Chance 2 (pool given): as many points drawn from the pool (closer than the average trunk?).
    'one' = axes with exactly one of the points within HALF a spacing. Returns a dict (None if < 8 points)"""
    from scipy.spatial import ConvexHull
    x = x[in_hull(q, x)]
    if len(x) < 8:
        return None
    tr = cKDTree(q)
    hull = q[ConvexHull(q).vertices]
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    U = rng.uniform(lo, hi, (40000, 2))
    U = U[in_hull(q, U)]
    dq, jq = tr.query(x)
    ones = lambda dd, jj: int((np.bincount(jj[dd <= HALF * sp], minlength=len(q)) == 1).sum())   # noqa: E731
    nd, n1 = [], []
    for _ in range(n_null):
        r = U[rng.choice(len(U), len(x), replace=False)]
        dr, jr = tr.query(r)
        nd.append(np.median(dr))
        n1.append(ones(dr, jr))
    nd, n1 = np.array(nd), np.array(n1)
    out = dict(n=len(x), to_axis_um=float(np.median(dq)), uniform_um=float(np.median(nd)), ratio=float(np.median(dq) / np.median(nd)),
               p_closer=float((nd <= np.median(dq)).mean()), p_farther=float((nd >= np.median(dq)).mean()), within_half=float((dq <= HALF * sp).mean()),
               with_1=ones(dq, jq), with_1_uniform=float(n1.mean()), p_more_ones=float((n1 >= ones(dq, jq)).mean()), axes=len(q))
    if pool is not None:
        pool = pool[in_hull(q, pool)]
        pd_ = np.array([np.median(tr.query(pool[rng.choice(len(pool), len(x), replace=False)])[0]) for _ in range(n_null)])
        out.update(pool_um=float(np.median(pd_)), ratio_pool=float(np.median(dq) / np.median(pd_)), p_closer_pool=float((pd_ <= np.median(dq)).mean()))
    return out


def show_tests(Gp, sp, what):
    print(f"   {what}: distance of a trunk to the nearest axis / the same number of points at uniform random positions (1 = no relation; * = closer than chance "
          f"at p < 0.05, # = farther); one column = {sp:.1f} um")
    piv = Gp.pivot(index="group", columns="depth", values="ratio")
    sig = Gp.assign(m=np.where(Gp.p_closer < 0.05, "*", np.where(Gp.p_farther < 0.05, "#", " "))).pivot(index="group", columns="depth", values="m")
    print("     depth      " + " ".join(f"{c:5.2f} " for c in piv.columns))
    for g in piv.index:
        print(f"     {g:<10} " + " ".join(("  .   " if np.isnan(v) else f"{v:4.2f}{sig.loc[g, c]} ") for c, v in piv.loc[g].items()))
    print(f"   axes holding EXACTLY ONE trunk of the group within {HALF} spacing, observed / uniform random positions (* = more than chance at p < 0.05):")
    piv1 = Gp.assign(t=[f"{a}/{b:.0f}{'*' if p < 0.05 else ' '}" for a, b, p in zip(Gp.with_1, Gp.with_1_uniform, Gp.p_more_ones)]).pivot(index="group", columns="depth", values="t")
    print("     depth      " + " ".join(f"{c:>6.2f}" for c in piv1.columns))
    for g in piv1.index:
        print(f"     {g:<10} " + " ".join(f"{(v if isinstance(v, str) else '.'):>6}" for v in piv1.loc[g]))


def make_bundles(T, order, cut=None, quiet=False):
    """bundles of the labeled lamina cells from their mean position over the distal slabs. Returns (members
    DataFrame root, group, u1, u2, bundle; the cut used)"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.ndimage import gaussian_filter1d
    kd = max(i for i, dep in enumerate(order) if dep <= DISTAL)
    L = T[T.group.isin(LAMINA) & (T.k <= kd)]
    n = L.groupby("root").size()
    L = L[L.root.isin(n.index[n >= 2])]
    Mb = L.groupby("root").agg(group=("group", "first"), u1=("u1", "mean"), u2=("u2", "mean"), slabs=("k", "size")).reset_index()
    Q = Mb[["u1", "u2"]].to_numpy(float)
    dd = np.linalg.norm(Q[:, None] - Q[None], axis=2)[np.triu_indices(len(Q), 1)]
    h, ed = np.histogram(dd, bins=np.arange(0, 12.01, 0.25))
    ctr = 0.5 * (ed[1:] + ed[:-1])
    hs = gaussian_filter1d(h / np.maximum(ctr, 0.1), 1.5)
    w = (ctr > 1.0) & (ctr < 5.5)
    dip = float(ctr[w][np.argmin(hs[w])])
    cut = cut or dip
    Mb["bundle"] = fcluster(linkage(Q, "average"), cut, "distance")
    if not quiet:
        print(f"   lamina-cell trunks in >= 2 of the distal slabs (depth <= {DISTAL}): {len(Mb)} ({Mb.group.value_counts().to_dict()}); fewest pairs at {dip:.2f} um "
              f"-> bundles = average-linkage clusters cut at {cut:.2f} um")
    return Mb, cut


def bundles(run):
    d, T, fr = load(run)
    order = fr["order"]
    nk = len(order)
    half = TK.SIZE / 2
    Tp = T[T.slabs >= POOL]                                   # the trunks (the pool for chance, the flow)
    print(f"Aedes run {run}: {T.root.nunique():,} paths, {Tp.root.nunique():,} of them trunks (>= {POOL} slabs), in {nk} slabs")
    Mb, cut = make_bundles(T, order)
    B = Mb.groupby("bundle").agg(u1=("u1", "mean"), u2=("u2", "mean"), n=("root", "size"), types=("group", lambda s: ",".join(sorted(s)))).reset_index()
    comp = pd.crosstab(Mb.bundle, Mb.group).reindex(columns=LAMINA, fill_value=0)
    B = B.join(comp, on="bundle")
    kref = order.index(0.10)
    p_ref = (np.c_[B[["u1", "u2"]].to_numpy(float), np.ones(len(B))] @ np.linalg.inv(fr["M"][kref]).T)[:, :2]
    B["inner"] = (np.abs(p_ref) < half - 3).all(axis=1)
    big = B[B.n >= 3].reset_index(drop=True)
    C = big[["u1", "u2"]].to_numpy(float)
    nn = cKDTree(C).query(C, k=2)[0][:, 1]
    sp = TT.spacing_of(C)
    rad = np.hypot(Mb.u1 - Mb.bundle.map(B.set_index("bundle").u1), Mb.u2 - Mb.bundle.map(B.set_index("bundle").u2))
    ci = comp.loc[B[B.inner & (B.n >= 3)].bundle]
    print(f"   {len(B)} bundles, {len(big)} of >= 3 labeled trunks ({int((B.inner & (B.n >= 3)).sum())} of them > 3 um inside the patch); a trunk sits {rad.median():.2f} um from "
          f"its bundle's centre; nearest bundle {np.median(nn):.2f} um, regularity {nn.mean() / nn.std():.1f}; spacing from their density {sp:.2f} um")
    print(f"   inner bundles: exactly one each of L1-L5: {int((ci[['L1', 'L2', 'L3', 'L4', 'L5']] == 1).all(axis=1).sum())}; at most one of each type: "
          f"{int((ci <= 1).all(axis=1).sum())} of {len(ci)}; labeled trunks per bundle: " + ", ".join(f"{k}: {v}" for k, v in ci.sum(axis=1).value_counts().sort_index().items()))
    # ---- axes through depth (bundles of >= 3 labeled trunks)
    memb = {b: Mb[Mb.bundle == b].root.to_numpy() for b in big.bundle}
    pos = {k: T[T.k == k].set_index("root")[["u1", "u2"]] for k in range(nk)}
    AX = np.full((len(big), nk, 2), np.nan)
    NM = np.zeros((len(big), nk), int)
    SC = np.full((len(big), nk), np.nan)
    for bi, b in enumerate(big.bundle):
        for k in range(nk):
            here = pos[k].index.intersection(memb[b])
            NM[bi, k] = len(here)
            if len(here) >= MIN_MEMB:
                q = pos[k].loc[here].to_numpy(float)
                AX[bi, k] = np.median(q, axis=0)
                SC[bi, k] = np.median(np.linalg.norm(q - AX[bi, k], axis=1))
    for bi in range(len(big)):
        if np.isnan(AX[bi, :, 0]).all():
            AX[bi, kref] = C[bi]
    for k in range(1, nk):                                    # carry the axes down by the local flow
        miss = np.isnan(AX[:, k, 0]) & ~np.isnan(AX[:, k - 1, 0])
        if miss.any():
            AX[miss, k] = AX[miss, k - 1] + flow(Tp, k - 1, k, AX[miss, k - 1])
    for k in range(nk - 2, -1, -1):                           # and up
        miss = np.isnan(AX[:, k, 0]) & ~np.isnan(AX[:, k + 1, 0])
        if miss.any():
            AX[miss, k] = AX[miss, k + 1] + flow(Tp, k + 1, k, AX[miss, k + 1])
    # inside the patch (3 um from its edge) at each slab, in that slab's own coordinates
    INN = np.zeros((len(big), nk), bool)
    for k in range(nk):
        p = (np.c_[AX[:, k], np.ones(len(big))] @ np.linalg.inv(fr["M"][k]).T)[:, :2]
        INN[:, k] = (np.abs(p) < half - 3).all(axis=1)
    rows = []
    for bi, b in enumerate(big.bundle):
        for k in range(nk):
            xyz = to_xyz(fr, k, AX[bi, k][None])[0]
            rows.append(dict(bundle=int(b), depth=order[k], k=k, u1=AX[bi, k, 0], u2=AX[bi, k, 1], members_here=int(NM[bi, k]), followed=bool(NM[bi, k] >= MIN_MEMB),
                             scatter_um=SC[bi, k], x=xyz[0], y=xyz[1], z=xyz[2]))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(d, "trunks_stack_axes.tsv"), sep="\t", index=False)
    big.to_csv(os.path.join(d, "trunks_stack_bundles.tsv"), sep="\t", index=False)
    Mb.to_csv(os.path.join(d, "trunks_stack_members.tsv"), sep="\t", index=False)
    drift = np.linalg.norm(AX[:, -1] - AX[:, kref], axis=1)
    print(f"   bundle axes: followed by >= {MIN_MEMB} members down to depth (median) {np.median([order[np.where(NM[i] >= MIN_MEMB)[0].max()] if (NM[i] >= MIN_MEMB).any() else np.nan for i in range(len(big))]):.2f}; "
          f"between depth 0.10 and {order[-1]} an axis moves {np.median(drift):.2f} um in the straightened frame")
    # ---- per slab: members left, scatter, regularity of the axes
    typ = Mb.set_index("root").group
    dep_rows = []
    for k in range(nk):
        here = pos[k].index.intersection(Mb[Mb.bundle.isin(big.bundle)].root)
        cnt = typ.loc[here].value_counts()
        q = AX[:, k]
        nnk = cKDTree(q).query(q, k=2)[0][:, 1]
        dep_rows.append(dict(depth=order[k], s_um=fr["s"][k], bundles_followed=int((NM[:, k] >= MIN_MEMB).sum()), members=len(here), **{t: int(cnt.get(t, 0)) for t in LAMINA},
                             scatter_um=float(np.nanmedian(SC[:, k])) if (NM[:, k] >= MIN_MEMB).any() else np.nan, axis_nn_um=float(np.median(nnk)),
                             axis_regularity=float(nnk.mean() / nnk.std()), trunks=int((Tp.k == k).sum())))
    D = pd.DataFrame(dep_rows)
    D.to_csv(os.path.join(d, "trunks_stack_depth.tsv"), sep="\t", index=False)
    print("   PER SLAB: bundles still followed by their own members, labeled members left (by type), their scatter around the axis, spacing and regularity of the axes:")
    print("   " + D.round(2).to_string(index=False).replace("\n", "\n   "))
    # ---- the other cell groups against the axes
    rng = np.random.default_rng(0)
    grp_rows = []
    G1 = T.drop_duplicates("root").set_index("root").group
    for k in range(nk):
        q = AX[INN[:, k], k]
        pk = Tp[Tp.k == k].set_index("root")[["u1", "u2"]]
        pool = pk.to_numpy(float)
        gk = G1.loc[pk.index].to_numpy()
        for g in ["all trunks"] + sorted(set(gk) - {""}):
            m = np.ones(len(gk), bool) if g == "all trunks" else gk == g
            if m.sum() < 10:
                continue
            r = axes_test(q, pool[m], sp, rng, pool=None if g == "all trunks" else pool)
            if r is not None and r["n"] >= 10:
                grp_rows.append(dict(depth=order[k], group=g, **r))
    Gp = pd.DataFrame(grp_rows)
    Gp.to_csv(os.path.join(d, "trunks_stack_groups.tsv"), sep="\t", index=False)
    show_tests(Gp[Gp.group != "all trunks"], sp, "CELL GROUPS against the bundle axes")
    g0 = Gp[Gp.group == "all trunks"]
    print("   ALL trunks (the labeled lamina axons among them), distance to the nearest axis / uniform random positions, by depth: "
          + " ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(g0.depth, g0.ratio)))
    # ---- every typed cell: its bundle
    cell_rows = []
    for r, s in T[T.group != ""].groupby("root"):
        ks = s.k.to_numpy()
        x = s[["u1", "u2"]].to_numpy(float)
        dd = np.linalg.norm(AX[:, ks] - x[None], axis=2)              # [bundle, slab]
        j = dd.argmin(axis=0)
        b = int(np.bincount(j, minlength=len(big)).argmax())
        cell_rows.append(dict(root=r, group=s.group.iloc[0], slabs=len(s), depth_from=order[ks.min()], depth_to=order[ks.max()], bundle=int(big.bundle[b]),
                              to_axis_um=float(np.median(dd[b])), share_of_slabs_nearest=float((j == b).mean()), member=bool(r in memb[big.bundle[b]])))
    Cc = pd.DataFrame(cell_rows)
    Cc["root"] = Cc.root.astype(str)
    Cc.to_csv(os.path.join(d, "trunks_stack_cells.tsv"), sep="\t", index=False)
    print("   EVERY TYPED CELL -> the bundle axis it runs nearest to (median distance; share of its slabs in which that axis is the nearest):")
    print("   " + Cc.groupby("group").agg(cells=("root", "size"), to_axis_um=("to_axis_um", "median"), same_axis=("share_of_slabs_nearest", "median"),
                                          within_half=("to_axis_um", lambda v: float((v <= HALF * sp).mean()))).round(2).to_string().replace("\n", "\n   "))
    # ---- unlabeled fibers that travel with a bundle through the distal slabs
    kd = max(i for i, dep in enumerate(order) if dep <= DISTAL)
    lab = set(Mb.root)
    Dn = T[(T.k <= kd) & ~T.root.isin(lab)]
    n = Dn.groupby("root").size()
    Dn = Dn[Dn.root.isin(n.index[n >= 3])]

    def near_axes(Ax):
        dd = np.full(len(Dn), np.nan)
        jj = np.full(len(Dn), -1)
        for k in range(kd + 1):
            m = (Dn.k == k).to_numpy()
            if m.any():
                dd[m], jj[m] = cKDTree(Ax[:, k]).query(Dn[m][["u1", "u2"]].to_numpy(float))
        return Dn.assign(dist=dd, j=jj).groupby("root").agg(dist=("dist", "max"), j=("j", lambda v: v.value_counts().index[0]), same=("j", lambda v: v.nunique() == 1),
                                                           group=("group", "first"), area=("area_um2", "median"))

    obs = near_axes(AX)
    co_rows = []
    for rr in (0.75, 1.0, 1.5, 2.0):
        o = int(((obs.dist <= rr) & obs.same).sum())
        nul = []
        for _ in range(20):
            ang = rng.uniform(0, 2 * np.pi)
            sh = near_axes(AX + 0.5 * sp * np.array([np.cos(ang), np.sin(ang)])[None, None])
            nul.append(int(((sh.dist <= rr) & sh.same).sum()))
        co_rows.append(dict(within_um=rr, fibers=o, moved_axes=float(np.mean(nul)), excess=o - float(np.mean(nul)), per_bundle=(o - float(np.mean(nul))) / len(big)))
    Co = pd.DataFrame(co_rows)
    print(f"   UNLABELED fibers that stay within r um of ONE bundle axis in all their distal slabs (>= 3 of depth <= {DISTAL}; {Dn.root.nunique():,} candidates), "
          f"against the axes moved aside by half a spacing:")
    print("   " + Co.round(2).to_string(index=False).replace("\n", "\n   "))
    cot = obs[(obs.dist <= 1.0) & obs.same].reset_index()
    cot["bundle"] = big.bundle.to_numpy()[cot.j.to_numpy()]
    cot["root"] = cot.root.astype(str)
    cot.drop(columns=["j", "same"]).to_csv(os.path.join(d, "trunks_stack_cotravel.tsv"), sep="\t", index=False)
    print(f"   of the {len(cot)} within 1 um: typed otherwise {cot[cot.group != ''].group.value_counts().to_dict()}; per bundle: "
          + ", ".join(f"{k}: {v}" for k, v in cot.bundle.value_counts().reindex(big.bundle, fill_value=0).value_counts().sort_index().items()))
    print(f"   written trunks_stack_axes.tsv, _bundles.tsv, _members.tsv, _depth.tsv, _groups.tsv, _cells.tsv, _cotravel.tsv in {d}")


def wiring(run, min_syn=5):
    """does a trunk's nearest bundle axis agree with the cell's WIRING? Per typed medulla cell: the bundle whose
    labeled lamina axons give it the most synapses (the run's synapse table; no network) against the bundle axis
    its trunk runs nearest to. Chance = the cells' wiring bundles dealt at random among the cells of the group.
    Writes trunks_stack_wiring.tsv (per cell), trunks_stack_wiring_groups.tsv"""
    d, T, fr = load(run)
    A = pd.read_csv(os.path.join(d, "trunks_stack_axes.tsv"), sep="\t")
    Mb = pd.read_csv(os.path.join(d, "trunks_stack_members.tsv"), sep="\t")
    bl = sorted(A.bundle.unique())
    bi = {b: i for i, b in enumerate(bl)}
    nk = A.k.max() + 1
    AX = np.zeros((len(bl), nk, 2))
    AX[A.bundle.map(bi).to_numpy(), A.k.to_numpy()] = A[["u1", "u2"]].to_numpy(float)
    kref = fr["order"].index(0.10)
    sp = TT.spacing_of(AX[:, kref])
    Mb = Mb[Mb.bundle.isin(bl)]
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    cells = T[(T.group != "") & ~T.group.isin(LAMINA + ["R8"])]
    S = S[S.pre.isin(set(Mb.root)) & S.post.isin(set(cells.root))]
    S = S.assign(bundle=S.pre.map(Mb.set_index("root").bundle), pre_type=S.pre.map(Mb.set_index("root").group))
    W = S.groupby(["post", "bundle"]).size().rename("syn").reset_index()
    tot = W.groupby("post").syn.sum()
    top = W.sort_values("syn", ascending=False).drop_duplicates("post").set_index("post")
    rows = []
    hull_q = AX[:, kref]
    for r, s in cells.groupby("root"):
        if r not in top.index or tot[r] < min_syn:
            continue
        ks = s.k.to_numpy()
        x = s[["u1", "u2"]].to_numpy(float)
        dd = np.median(np.linalg.norm(AX[:, ks] - x[None], axis=2), axis=1)      # per bundle: median distance over the trunk's slabs
        rank = np.argsort(np.argsort(dd))
        bw = bi[int(top.bundle[r])]
        main_type = S[(S.post == r) & (S.bundle == top.bundle[r])].pre_type.value_counts().index[0]
        v = np.median(x - AX[bw, ks], axis=0)                                    # the trunk's offset from its wiring bundle's axis
        rows.append(dict(root=str(r), group=s.group.iloc[0], lamina_syn=int(tot[r]), wiring_bundle=int(top.bundle[r]), share_from_it=float(top.syn[r] / tot[r]),
                         bundles_giving=int((W.post == r).sum()), main_input_type=main_type, nearest_bundle=int(bl[int(np.argmin(dd))]),
                         to_nearest_um=float(dd.min()), to_wiring_um=float(dd[bw]), wiring_rank=int(rank[bw]) + 1, off1=float(v[0]), off2=float(v[1]),
                         inside=bool(in_hull(hull_q, np.median(x, axis=0)[None])[0])))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(d, "trunks_stack_wiring.tsv"), sep="\t", index=False)
    R = R[R.inside]
    rng = np.random.default_rng(0)
    out = []
    print(f"Aedes run {run}: WIRING against TRUNK POSITION. Typed medulla cells with >= {min_syn} synapses from the labeled lamina axons of the {len(bl)} bundles and a "
          f"trunk inside the bundles' field: {len(R)}; one column = {sp:.1f} um")
    for g, s in list(R.groupby("group")) + [("all", R)]:
        if len(s) < 8:
            continue
        same = (s.wiring_bundle == s.nearest_bundle).mean()
        # chance: the wiring bundles dealt at random among these cells (keeps where the cells and the bundles are)
        nb = s.nearest_bundle.to_numpy()
        wb = s.wiring_bundle.to_numpy()
        nul = np.array([(rng.permutation(wb) == nb).mean() for _ in range(2000)])
        # a fixed place in the column? the offsets trunk - wiring axis of the cells whose wiring bundle is among the 3 nearest
        V = s[s.wiring_rank <= 3][["off1", "off2"]].to_numpy(float)
        mv = V.mean(axis=0)
        nv = np.array([np.linalg.norm((V * rng.choice([-1.0, 1.0], (len(V), 1))).mean(axis=0)) for _ in range(2000)])   # the same offsets with random signs
        out.append(dict(group=g, cells=len(s), lamina_syn=float(s.lamina_syn.median()), main_input=s.main_input_type.value_counts().index[0],
                        offset_um=float(np.linalg.norm(mv)), offset_deg=float(np.degrees(np.arctan2(mv[1], mv[0]))), offset_p=float((nv >= np.linalg.norm(mv)).mean()),
                        share_from_one_bundle=float(s.share_from_it.median()), bundles_giving=float(s.bundles_giving.median()),
                        wiring_is_nearest=float(same), chance=float(nul.mean()), p=float((nul >= same).mean()),
                        wiring_in_nearest_3=float((s.wiring_rank <= 3).mean()), to_wiring_um=float(s.to_wiring_um.median()), to_nearest_um=float(s.to_nearest_um.median()),
                        to_wiring_spacings=float(s.to_wiring_um.median() / sp)))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(d, "trunks_stack_wiring_groups.tsv"), sep="\t", index=False)
    print("   per group: synapses from labeled lamina axons (median), the lamina type that gives most, share of them from ONE bundle, bundles giving any; the WIRING bundle "
          "is the bundle NEAREST to the trunk (share; chance; p), is among the 3 nearest; distance from the trunk to the wiring bundle's axis and to the nearest axis:")
    print("   " + O.round(2).to_string(index=False).replace("\n", "\n   "))
    return O


def fly():
    """the control: the same test on the fly. Axes = the lamina axons L1 + L2 of each column (their mean position
    where both are there, else the one that is), in planes across the columns from depth 0.05 on; the trunks of
    Mi1, C3, Tm1, Tm2, Tm9, Mi4, Mi9, Tm20 (thickest crossing per cell) against them. Skeletons cached by trunks.py
    fly_fetch. Writes figures/motion/fly/trunks_stack_groups.tsv"""
    import ct1_terminals as CT
    d = run_dir("fly")
    F, H = TK.fly_homes()
    cache = pickle.load(open(os.path.join(d, "trunk_skels.pkl"), "rb"))
    H = H[H.cell.isin(list(cache["skel"]))].set_index("cell")
    c0 = np.asarray(cache["centre"], float)
    cref = CT.slide(F, c0[None], 0.5)[0]
    a = F.normal(cref[None])[0]
    e1 = np.cross(a, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    pre = {}
    for cell, sk in cache["skel"].items():
        if cell not in H.index:
            continue
        N = sk[["x", "y", "z"]].to_numpy(float)
        idx = pd.Series(np.arange(len(sk)), index=sk.node.to_numpy())
        par = idx.reindex(sk.parent.to_numpy()).to_numpy()
        ok = ~np.isnan(par)
        pre[cell] = (N, np.where(ok)[0], par[ok].astype(int), sk.radius.to_numpy())
    rng = np.random.default_rng(0)
    rows, own_rows = [], []
    for dep in np.arange(0.05, 0.751, 0.05):
        s = float((CT.slide(F, c0[None], dep)[0] - cref) @ a)
        rec = []
        for cell, (N, i, j, rad) in pre.items():
            hh = (N - cref) @ a - s
            x = np.where(hh[i] * hh[j] < 0)[0]
            if not len(x):
                continue
            kk = x[int(np.argmax(rad[i[x]] + rad[j[x]]))]
            t = hh[i[kk]] / (hh[i[kk]] - hh[j[kk]])
            pt = N[i[kk]] + t * (N[j[kk]] - N[i[kk]]) - cref
            rec.append((cell, H.type[cell], int(H.hex1[cell]), int(H.hex2[cell]), float(pt @ e1), float(pt @ e2)))
        R = pd.DataFrame(rec, columns=["cell", "group", "hex1", "hex2", "p1", "p2"])
        R = R[np.hypot(R.p1, R.p2) <= TK.FLY_R + 5]
        lam = R[R.group.isin(["L1", "L2"])]
        if lam.groupby(["hex1", "hex2"]).ngroups < 20:
            continue
        Ax = lam.groupby(["hex1", "hex2"]).agg(p1=("p1", "mean"), p2=("p2", "mean"), n=("cell", "size"), spread=("p1", lambda v: float(np.ptp(v)))).reset_index()
        q = Ax[["p1", "p2"]].to_numpy(float)
        sp = TT.spacing_of(q)
        both = lam.groupby(["hex1", "hex2"]).filter(lambda g: len(g) == 2)
        pair = both.groupby(["hex1", "hex2"]).apply(lambda g: float(np.hypot(g.p1.diff().iloc[-1], g.p2.diff().iloc[-1])), include_groups=False) if len(both) else pd.Series(dtype=float)
        med = R[~R.group.isin(["L1", "L2"])]
        pool = med[["p1", "p2"]].to_numpy(float)
        key = {(h1, h2): i for i, (h1, h2) in enumerate(zip(Ax.hex1, Ax.hex2))}
        for g in ["all trunks"] + sorted(med.group.unique()):
            x = med if g == "all trunks" else med[med.group == g]
            if len(x) < 10:
                continue
            r = axes_test(q, x[["p1", "p2"]].to_numpy(float), sp, rng, pool=None if g == "all trunks" else pool)
            if r is None:
                continue
            xin = x[in_hull(q, x[["p1", "p2"]].to_numpy(float))]
            jn = cKDTree(q).query(xin[["p1", "p2"]].to_numpy(float))[1]
            own = np.array([key.get((h1, h2), -1) for h1, h2 in zip(xin.hex1, xin.hex2)])
            rows.append(dict(depth=round(float(dep), 2), group=g, **r, own_column=float((jn == own)[own >= 0].mean()), spacing_um=sp,
                             lamina_axes=len(q), l1_l2_apart_um=float(pair.median()) if len(pair) else np.nan))
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(d, "trunks_stack_groups.tsv"), sep="\t", index=False)
    g0 = G[G.group == "all trunks"]
    print("FLY control: axes = the L1 + L2 axons of each column; the trunks of 8 medulla cell types against them")
    print("   per depth: columns with an axis, L1 to L2 of one column (um), spacing (um); ALL medulla trunks: distance to the nearest axis (um), uniform random "
          "positions (um), ratio, share within half a spacing, share whose nearest axis is their OWN column's:")
    print("   " + g0[["depth", "lamina_axes", "l1_l2_apart_um", "spacing_um", "n", "to_axis_um", "uniform_um", "ratio", "p_closer", "within_half", "own_column"]]
          .round(2).to_string(index=False).replace("\n", "\n   "))
    show_tests(G[G.group != "all trunks"], float(G.spacing_um.median()), "FLY CELL TYPES against the L1 + L2 axes")
    own = G[G.group != "all trunks"].pivot(index="group", columns="depth", values="own_column")
    print("   share of trunks whose nearest axis is their own column's:")
    print("   " + own.round(2).to_string().replace("\n", "\n   "))
    return G


def link(run, n_bundles=7, gap=15.0):
    """a neuroglancer link (README scene, faab.nglink) of n_bundles neighbouring bundles: the labeled lamina axons of
    each bundle in one color, the bundle axes as lines, and (hidden) the medulla cells wired mostly by the middle
    bundle. Root ids are those of the run's checkpoint; they are checked with one read-only is_latest_roots call
    and outdated ones looked up one by one, `gap` s apart. Writes tmp/<run>_bundles_ng.txt"""
    import json
    import subprocess
    import time
    import caveclient
    from faab import ol_meshes
    from faab.clients.cave import DATASTACK, throttle
    from faab.config import TMP
    VIEW = np.array([16.0, 16.0, 45.0])
    d, T, fr = load(run)
    A = pd.read_csv(os.path.join(d, "trunks_stack_axes.tsv"), sep="\t")
    Mb = pd.read_csv(os.path.join(d, "trunks_stack_members.tsv"), sep="\t")
    W = pd.read_csv(os.path.join(d, "trunks_stack_wiring.tsv"), sep="\t")
    kref = fr["order"].index(0.10)
    a0 = A[A.k == kref].set_index("bundle")
    nm = Mb.groupby("bundle").size()
    nw = W[W.inside].groupby("wiring_bundle").size()
    score = (nm.reindex(a0.index).fillna(0) + nw.reindex(a0.index).fillna(0)) / (1 + np.hypot(a0.u1, a0.u2) / 10)
    mid = int(score.idxmax())
    dd = np.hypot(a0.u1 - a0.u1[mid], a0.u2 - a0.u2[mid]).sort_values()
    chosen = [int(b) for b in dd.index[:n_bundles]]
    wired = W[W.inside & (W.wiring_bundle == mid)]
    ids = np.array(sorted(set(Mb[Mb.bundle.isin(chosen)].root.tolist()) | set(int(r) for r in wired.root)), dtype=np.int64)
    client = caveclient.CAVEclient(DATASTACK)
    t = throttle(time.time() - 60, gap)
    latest = np.asarray(client.chunkedgraph.is_latest_roots(ids))
    now = dict(zip(ids.tolist(), ids.tolist()))
    print(f"bundle {mid} and its {n_bundles - 1} nearest bundles: {len(ids)} cells; root ids still current: {int(latest.sum())}", flush=True)
    for r in ids[~latest].tolist():
        t = throttle(t, gap)
        new = np.asarray(client.chunkedgraph.get_latest_roots(r)).astype(np.int64).tolist()
        now[r] = new[0] if len(new) == 1 else -1
        print(f"   {r} -> {new}", flush=True)
    neurons, lines = [], []
    for i, b in enumerate(chosen):
        s = Mb[Mb.bundle == b]
        cur = [str(now[r]) for r in s.root if now[r] > 0]
        tag = "middle bundle" if b == mid else f"neighbouring bundle {i}"
        neurons.append({"name": f"{tag}: lamina axons ({', '.join(sorted(s.group))})", "color": OKABE[1:][i % 7], "ids": cur})
        ax = A[A.bundle == b].sort_values("k")
        P = np.round(ax[["x", "y", "z"]].to_numpy(float) * 1000.0 / VIEW).astype(int)
        lines += [[[int(v) for v in P[j]], [int(v) for v in P[j + 1]]] for j in range(len(P) - 1)]
    cur = [str(now[int(r)]) for r in wired.root if now[int(r)] > 0]
    neurons.append({"name": f"medulla cells that get most of their lamina input from the middle bundle ({len(cur)}, hidden)", "color": "#999999",
                    "ids": cur, "visible": False})
    home = np.round(a0.loc[mid, ["x", "y", "z"]].to_numpy(float) * 1000.0 / VIEW).astype(int)
    spec = {"neurons": neurons, "annotations": [{"name": "bundle axes (followed down from the distal medulla)", "color": "#F0E442", "lines": lines}],
            "meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"]}], "layout": "xy-3d", "image": True, "position": [int(v) for v in home],
            "scale": 9000, "compact": True, "select": neurons[0]["name"], "out": os.path.join(TMP, f"{run}_bundles_ng.txt")}
    p = os.path.join(TMP, f"{run}_bundles_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(ol_meshes.__file__), "nglink.py"), p], cwd=os.path.dirname(TMP.rstrip("/")), check=True,
                   capture_output=True)
    print(f"   link written {spec['out']} ({len(open(spec['out']).read()):,} characters); bundles " + ", ".join(
        f"{b}: {int(nm.get(b, 0))} axons" for b in chosen) + f"; {len(cur)} medulla cells wired by bundle {mid} ({wired.group.value_counts().to_dict()})")


def page(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, T, fr = load(run)
    order = fr["order"]
    A = pd.read_csv(os.path.join(d, "trunks_stack_axes.tsv"), sep="\t")
    Mb = pd.read_csv(os.path.join(d, "trunks_stack_members.tsv"), sep="\t")
    D = pd.read_csv(os.path.join(d, "trunks_stack_depth.tsv"), sep="\t")
    G = pd.read_csv(os.path.join(d, "trunks_stack_groups.tsv"), sep="\t")
    Wg = pd.read_csv(os.path.join(d, "trunks_stack_wiring_groups.tsv"), sep="\t")
    Gf = pd.read_csv(os.path.join(run_dir("fly"), "trunks_stack_groups.tsv"), sep="\t")
    col = dict(zip(LAMINA, OKABE[1:7]))
    kref = order.index(0.10)
    fig_ = plt.figure(figsize=(18, 16.5))
    gs = fig_.add_gridspec(3, 6, height_ratios=[1.25, 1, 0.9])
    # (A) the distal section
    q = fig_.add_subplot(gs[0, 0:3])
    t0 = T[T.k == kref]
    q.scatter(t0.u1, t0.u2, s=5, c="#c8c8c8", lw=0, label=f"every fiber followed through >= 2 slabs ({len(t0):,})")
    ax0 = A[A.k == kref]
    q.scatter(ax0.u1, ax0.u2, s=420, facecolors="none", edgecolors="#000000", linewidths=0.9, label=f"bundle of >= 3 labeled lamina axons ({len(ax0)})")
    m0 = t0[t0.root.isin(Mb.root)]
    for t in LAMINA:
        s = m0[m0.group == t]
        q.scatter(s.u1, s.u2, s=34, c=col[t], edgecolors="#000000", linewidths=0.3, label=f"{t} ({len(s)})")
    q.set_aspect("equal")
    q.set_xlabel("um")
    q.set_ylabel("um")
    q.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False)
    q.set_title("Distal medulla (depth 0.10), cut across the columns:\nthe lamina axons travel in bundles, one bundle about every 6 um", fontsize=11, loc="left")
    # (B) side view of a strip
    q = fig_.add_subplot(gs[0, 3:6])
    c2 = float(np.median(ax0.u2))
    strip = ax0[np.abs(ax0.u2 - c2) < 3.5].bundle.tolist()
    sdep = np.array(fr["s"]) - fr["s"][0]
    for r, s in T[T.group.isin(["Mi1-like", "c02", "c04"]) & (T.slabs >= POOL)].groupby("root"):
        if abs(s.u2.median() - c2) < 3.5:
            q.plot(s.u1, sdep[s.k.to_numpy()], color={"Mi1-like": "#000000", "c02": "#CC79A7", "c04": "#999999"}[s.group.iloc[0]], lw=1.0, alpha=0.8)
    for b in strip:
        a = A[A.bundle == b].sort_values("k")
        f = a.followed.to_numpy()
        q.plot(a.u1, sdep[a.k.to_numpy()], color="#0072B2", lw=0.8, ls=":")
        if f.any():
            q.plot(a.u1[f], sdep[a.k.to_numpy()][f], color="#0072B2", lw=5, alpha=0.25, solid_capstyle="round")
        for r in Mb[Mb.bundle == b].root:
            s = T[T.root == r]
            q.plot(s.u1, sdep[s.k.to_numpy()], color=col[s.group.iloc[0]], lw=1.4)
    for lbl, c_, ls in (("bundle axis (thick: followed by its own axons, dotted: carried on)", "#0072B2", ":"), ("Mi1-like trunk", "#000000", "-"),
                        ("c02 trunk", "#CC79A7", "-"), ("c04 trunk", "#999999", "-")):
        q.plot([], [], color=c_, ls=ls, lw=1.6, label=lbl)
    for t in LAMINA:
        q.plot([], [], color=col[t], lw=1.6, label=f"{t} axon")
    q.invert_yaxis()
    q.set_xlabel("um across the columns (straightened: a fiber that runs with the columns is vertical)")
    q.set_ylabel("um below the distal face, along the columns")
    q.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    q.set_title("Side view of one 7 um thick strip: the bundles run straight down and thin out;\nthe medulla cells' trunks run between them", fontsize=11, loc="left")
    # (C) members left
    q = fig_.add_subplot(gs[1, 0:2])
    for t in LAMINA:
        q.plot(D.depth, D[t], color=col[t], lw=2, marker="o", ms=3, label=t)
    q.set_xlabel("medulla depth (0 = distal face)")
    q.set_ylabel("labeled axons still in their bundle")
    q.legend(frameon=False, fontsize=9)
    q.set_title("How deep each lamina cell type runs", fontsize=11, loc="left")
    # (D) distance to the nearest axis, Aedes and fly
    for q, GG, names, ttl in ((fig_.add_subplot(gs[1, 2:4]), G, ["L4", "L5", "Mi1-like", "c02", "c04"], "Aedes: trunks against the bundle axes"),
                              (fig_.add_subplot(gs[1, 4:6]), Gf, ["C3", "Mi1", "Mi4", "Mi9", "Tm1", "Tm2"], "Fly: trunks against the L1 + L2 axons of each column")):
        for nme, c_ in zip(names, OKABE):
            s = GG[GG.group == nme]
            q.plot(s.depth, s.ratio, color=c_, lw=2, marker="o", ms=3, label=nme)
        q.axhline(1, color="#888888", lw=0.8)
        q.set_ylim(0, 1.5)
        q.set_xlim(0, 0.8)
        q.set_xlabel("medulla depth")
        q.set_ylabel("distance to the nearest bundle / chance")
        q.legend(frameon=False, fontsize=8, ncol=2)
        q.set_title(ttl + "\n(1 = no relation, below 1 = they run with the bundle)", fontsize=11, loc="left")
    # (E) wiring against position
    q = fig_.add_subplot(gs[2, 0:3])
    w = Wg[Wg.group != "all"]
    xx = np.arange(len(w))
    q.bar(xx - 0.27, w.wiring_is_nearest, 0.27, color="#0072B2", label="the bundle that wires the cell is the bundle NEAREST to its trunk")
    q.bar(xx, w.wiring_in_nearest_3, 0.27, color="#56B4E9", label="... is among the 3 nearest")
    q.bar(xx + 0.27, w.chance, 0.27, color="#bdbdbd", label="nearest, by chance")
    q.set_xticks(xx)
    q.set_xticklabels([f"{g}\n({n} cells)" for g, n in zip(w.group, w.cells)])
    q.set_ylim(0, 1)
    q.set_ylabel("share of cells")
    q.legend(frameon=False, fontsize=9)
    q.set_title("Aedes: does a trunk's position tell which bundle the cell is wired to?\n(wiring bundle = the bundle whose lamina axons give the cell the most synapses)",
                fontsize=11, loc="left")
    q = fig_.add_subplot(gs[2, 3:6])
    f0 = Gf[Gf.group != "all trunks"].pivot(index="depth", columns="group", values="own_column")
    for nme, c_ in zip(["C3", "Mi1", "Mi4", "Mi9", "Tm1", "Tm2", "Tm9", "Tm20"], OKABE):
        if nme in f0.columns:
            q.plot(f0.index, f0[nme], color=c_, lw=2, marker="o", ms=3, label=nme)
    q.set_ylim(0, 1.02)
    q.set_xlabel("medulla depth")
    q.set_ylabel("share of cells")
    q.legend(frameon=False, fontsize=8, ncol=4)
    q.set_title("Fly: the nearest L1 + L2 axis is the cell's own (published) column", fontsize=11, loc="left")
    for z in fig_.axes:
        z.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    p = os.path.join(d, "trunks_stack.png")
    plt.savefig(p, dpi=90)
    print(f"written {p}")
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    html = ("<!doctype html><meta charset='utf-8'><title>Following the lamina bundles through the medulla</title>"
            "<body style='font-family:Helvetica,Arial,sans-serif;max-width:1600px;margin:24px auto;line-height:1.45'>"
            "<h1>Following the lamina bundles through the medulla</h1>"
            "<p>One 40 um patch of the right medulla, cut across the columns at 19 depths from the distal face to depth 0.75. "
            "Every fiber is followed from slab to slab. The lamina axons travel in tight bundles that run straight down "
            "and thin out as each cell type ends. The medulla cells' trunks do not join the bundles, but each one runs "
            "about half a column from the bundle it is wired to.</p>"
            f"<img src='data:image/png;base64,{b64}' style='max-width:100%'></body>")
    hp = os.path.join(d, "trunks_stack.html")
    open(hp, "w").write(html)
    print(f"written {hp}")


if __name__ == "__main__":
    a_ = sys.argv[1:]
    if a_ == ["fly"]:
        fly()
    elif len(a_) == 2 and a_[0] == "page":
        page(a_[1])
    elif len(a_) == 2 and a_[0] == "link":
        link(a_[1])
    elif len(a_) == 2 and a_[0] == "wiring":
        wiring(a_[1])
    elif len(a_) == 2 and a_[0] == "paths":
        paths(a_[1])
    elif len(a_) == 2 and a_[0] == "bundles":
        bundles(a_[1])
    else:
        sys.exit(__doc__)
