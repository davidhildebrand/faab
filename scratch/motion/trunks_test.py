"""Do main trunks show columns? Tests on fibers FOLLOWED THROUGH THREE PLANES across the column axis, the same for
the fly (skeletons, neuPrint) and Aedes (segmentation cross-sections, trunks.py).
(David 2026-12-10: "It can be 'one fascicle per column' and that is already informative. Go ahead with the
trunk-based cross-section test.")

A profile that crosses one 1 um slab is not yet a trunk: arbor branches cross slabs too (only a third of them are
found again 3 um deeper). A THROUGH-TRUNK is a fiber found in all three planes ~3 um apart, within REACH um of where
the common drift between the planes puts it. One trunk per typed cell = its thickest through-trunk.
  same group      are the trunks of one cell group spread out (a mosaic: one per column)? Nearest same-group trunk,
                  regularity (mean / sd of those distances), same-group pairs closer than 2 / 3 / 4 um, against as
                  many trunks drawn at random from the pool (all through-trunks, or all typed trunks).
  different groups  do trunks of different groups travel together (a shared bundle per column)? Distance from a
                  trunk of A to the nearest trunk of B, against B drawn at random from the pool. And is B at a FIXED
                  OFFSET from A (in register without touching)? Scatter of the A -> nearest-B vectors around their
                  median, against the same null.
  follow          how far a trunk moves sideways between the outer planes against the common drift, and how many
                  of its 6 nearest trunks are still among its 6 nearest (a bundle keeps its members).
  all trunks      (Aedes) pairs of through-trunks by distance against chance (bundles = more pairs at short
                  distances, then fewer), and the strongest regular pattern.
Planes: Aedes medulla depths 0.46 / 0.50 / 0.54 (the layer with the fewest synapses, between the arbor layers); fly:
the depth with the fewest synapses of the sampled cells, +- DZ um.
Writes figures/motion/<run>/trunks_through.tsv, trunks_groups.tsv, trunks_group_pairs.tsv, trunks_summary.tsv (and
the same in figures/motion/fly/), trunks.png, trunks.html.
Usage: trunks_test.py aedes RUN | fly | page RUN"""
import base64
import os
import pickle
import sys

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trunks as TK  # noqa: E402
from common import run_dir  # noqa: E402

MID = (0.46, 0.50, 0.54)
REACH = 2.5           # um: a fiber may sit this far from where the common drift puts it in the next plane
DZ = 3.0              # um between the fly's planes
RS = (2.0, 3.0, 4.0)  # um: 'close' for the same-group pair counts
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


# ------------------------------------------------------------------ following fibers through the planes
def affine_fit(A, B):
    """B ~ [A, 1] W, refitted without the worst residuals"""
    M = np.c_[A, np.ones(len(A))]
    W, *_ = np.linalg.lstsq(M, B, rcond=None)
    r = np.linalg.norm(B - M @ W, axis=1)
    k = r < max(3.0, 3 * np.median(r))
    W, *_ = np.linalg.lstsq(M[k], B[k], rcond=None)
    return W


def link(B, O, reach=REACH):
    """for every profile of B: the profile of O with the same id nearest to where the common drift (an affine map
    fitted on the ids with one profile in each plane) puts it. Returns (row of O or -1, distance)"""
    nB, nO = B.groupby("id").size(), O.groupby("id").size()
    one = nB.index[nB == 1].intersection(nO.index[nO == 1])
    W = np.array([[1.0, 0], [0, 1.0], [0, 0]])
    if len(one) >= 10:
        W = affine_fit(B.set_index("id").loc[one, ["p1", "p2"]].to_numpy(float), O.set_index("id").loc[one, ["p1", "p2"]].to_numpy(float))
    pred = np.c_[B[["p1", "p2"]].to_numpy(float), np.ones(len(B))] @ W
    M = pd.DataFrame({"id": B.id.to_numpy(), "i": np.arange(len(B)), "u1": pred[:, 0], "u2": pred[:, 1]}).merge(
        pd.DataFrame({"id": O.id.to_numpy(), "j": np.arange(len(O)), "q1": O.p1.to_numpy(), "q2": O.p2.to_numpy()}), on="id")
    M["dist"] = np.hypot(M.q1 - M.u1, M.q2 - M.u2)
    M = M.sort_values("dist").drop_duplicates("i")
    j, dd = np.full(len(B), -1), np.full(len(B), np.nan)
    j[M.i.to_numpy()], dd[M.i.to_numpy()] = M.j.to_numpy(), M.dist.to_numpy()
    j[~(dd <= reach)] = -1
    return j, dd


def through(planes):
    """planes: three DataFrames (id, group, p1, p2, area) in order along the columns. The middle plane's profiles
    found in both outer planes: id, group, area, p1, p2 (middle), lo1, lo2, hi1, hi2"""
    lo, mid, hi = [p.reset_index(drop=True) for p in planes]
    jl, _ = link(mid, lo)
    jh, _ = link(mid, hi)
    ok = (jl >= 0) & (jh >= 0)
    W = mid[ok].copy()
    W["lo1"], W["lo2"] = lo.p1.to_numpy()[jl[ok]], lo.p2.to_numpy()[jl[ok]]
    W["hi1"], W["hi2"] = hi.p1.to_numpy()[jh[ok]], hi.p2.to_numpy()[jh[ok]]
    return W.reset_index(drop=True), dict(mid=len(mid), in_lo=int((jl >= 0).sum()), in_hi=int((jh >= 0).sum()), both=int(ok.sum()))


def follow(W, k=6, seed=0):
    """sideways movement between the outer planes against the common drift, and neighbours kept"""
    A, B = W[["lo1", "lo2"]].to_numpy(float), W[["hi1", "hi2"]].to_numpy(float)
    res = np.linalg.norm(B - np.c_[A, np.ones(len(A))] @ affine_fit(A, B), axis=1)
    k = min(k, len(W) - 1)
    na, nb = cKDTree(A).query(A, k=k + 1)[1][:, 1:], cKDTree(B).query(B, k=k + 1)[1][:, 1:]
    kept = np.mean([len(set(x) & set(y)) for x, y in zip(na, nb)]) / k
    perm = np.random.default_rng(seed).permutation(len(W))
    nb_s = cKDTree(B[perm]).query(B[perm], k=k + 1)[1][:, 1:]          # neighbours if the second plane's positions were dealt at random
    chance = np.mean([len(set(x) & set(y)) for x, y in zip(na, nb_s)]) / k
    return dict(n=len(W), move_um=float(np.median(res)), move_p90=float(np.percentile(res, 90)), kept=float(kept), kept_chance=float(chance),
                neighbour_um=float(cKDTree(A).query(A, k=k + 1)[0][:, 1:].mean()))


# ------------------------------------------------------------------ tests
def group_tests(T, pool, n_null=1000, min_n=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []

    def stat(Q):
        tr = cKDTree(Q)
        nn = tr.query(Q, k=2)[0][:, 1]
        return [np.median(nn), nn.mean() / nn.std()] + [len(tr.query_pairs(r)) for r in RS]

    for g, n in T.group.value_counts().items():
        if n < min_n:
            continue
        Q = T[T.group == g][["p1", "p2"]].to_numpy(float)
        ob = np.array(stat(Q))
        nu = np.array([stat(pool[rng.choice(len(pool), n, replace=False)]) for _ in range(n_null)])
        rows.append(dict(group=g, n=n, nn_um=ob[0], nn_null=float(np.median(nu[:, 0])), regularity=ob[1], regularity_null=float(np.median(nu[:, 1])),
                         regularity_p=float((nu[:, 1] >= ob[1]).mean()),
                         **{f"pairs_{r:.0f}um": int(ob[2 + i]) for i, r in enumerate(RS)},
                         **{f"null_{r:.0f}um": float(nu[:, 2 + i].mean()) for i, r in enumerate(RS)},
                         **{f"p_{r:.0f}um": float((nu[:, 2 + i] <= ob[2 + i]).mean()) for i, r in enumerate(RS)}))
    return pd.DataFrame(rows)


def pair_tests(T, pool, n_null=300, min_n=10, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g for g, n in T.group.value_counts().items() if n >= min_n]
    P = {g: T[T.group == g][["p1", "p2"]].to_numpy(float) for g in groups}

    def stat(A, B):
        d, j = cKDTree(B).query(A)
        v = B[j] - A
        return np.median(d), np.median(np.linalg.norm(v - np.median(v, axis=0), axis=1))

    rows = []
    for a in groups:
        for b in groups:
            if a == b:
                continue
            ob = stat(P[a], P[b])
            pl = pool[~(cKDTree(P[a]).query(pool)[0] < 1e-6)]          # B never drawn onto A's own trunks
            nu = np.array([stat(P[a], pl[rng.choice(len(pl), len(P[b]), replace=False)]) for _ in range(n_null)])
            rows.append(dict(a=a, b=b, n_a=len(P[a]), n_b=len(P[b]), to_nearest_um=ob[0], null_um=float(np.median(nu[:, 0])),
                             ratio=ob[0] / np.median(nu[:, 0]), p_closer=float((nu[:, 0] <= ob[0]).mean()), p_farther=float((nu[:, 0] >= ob[0]).mean()),
                             scatter_um=ob[1], scatter_null=float(np.median(nu[:, 1])), scatter_ratio=ob[1] / np.median(nu[:, 1]),
                             p_scatter=float((nu[:, 1] <= ob[1]).mean())))
    return pd.DataFrame(rows)


def spacing_of(Q):
    """the hexagonal spacing that the points' density would give (um): sqrt(area per point / 0.866)"""
    return float(np.sqrt(ConvexHull(Q).volume / (0.866 * len(Q))))


def report(W, Wt, name, anchor, pools, out, extra=None, Wf=None):
    """W: all through-trunks; Wt: one trunk per typed cell (the tests); Wf: the typed trunks that were followed"""
    f = follow(W)
    ft = follow(Wt if Wf is None else Wf)
    sp = spacing_of(Wt[Wt.group == anchor][["p1", "p2"]].to_numpy(float))
    print(f"\n{name}: {len(W):,} through-trunks; one per typed cell: {len(Wt)} ({Wt.group.value_counts().to_dict()})")
    print(f"   one column = ~{sp:.1f} um (from the density of the {anchor} trunks)")
    print(f"   FOLLOW over {extra['span_um']:.1f} um along the columns: a trunk moves {f['move_um']:.2f} um sideways against the common drift (90%: {f['move_p90']:.2f}); "
          f"of its 6 nearest trunks ({f['neighbour_um']:.2f} um away) {f['kept']:.0%} are still among the 6 nearest (chance {f['kept_chance']:.0%})")
    print(f"   typed trunks only: moves {ft['move_um']:.2f} um; of the 6 nearest typed trunks ({ft['neighbour_um']:.2f} um away) {ft['kept']:.0%} kept (chance {ft['kept_chance']:.0%})")
    G, PR = [], []
    for pname, pool in pools.items():
        g = group_tests(Wt, pool).assign(pool=pname)
        p = pair_tests(Wt, pool).assign(pool=pname)
        G.append(g)
        PR.append(p)
        print(f"   SAME GROUP, spread out? (chance = as many trunks drawn from {pname})")
        print("   " + g[["group", "n", "nn_um", "nn_null", "regularity", "regularity_null", "regularity_p", "pairs_2um", "null_2um", "p_2um", "pairs_4um", "null_4um",
                         "p_4um"]].round(2).to_string(index=False).replace("\n", "\n   "))
        print(f"   DIFFERENT GROUPS ({len(p)} ordered pairs; chance = the other group drawn from {pname}): distance to the nearest trunk of the other group / chance: "
              f"median {p.ratio.median():.2f} (10-90%: {p.ratio.quantile(0.1):.2f}-{p.ratio.quantile(0.9):.2f}); closer than chance at p < 0.05: "
              f"{(p.p_closer < 0.05).sum()} pairs, farther: {(p.p_farther < 0.05).sum()}; a fixed offset (scatter below chance at p < 0.05): {(p.p_scatter < 0.05).sum()} "
              f"pairs, scatter / chance median {p.scatter_ratio.median():.2f}")
        s = p[(p.p_closer < 0.05) | (p.p_farther < 0.05) | (p.p_scatter < 0.05)].sort_values("ratio")
        if len(s):
            print("   " + s[["a", "b", "n_a", "n_b", "to_nearest_um", "null_um", "ratio", "p_closer", "p_farther", "scatter_um", "scatter_null", "p_scatter"]]
                  .round(2).head(40).to_string(index=False).replace("\n", "\n   "))
    G, PR = pd.concat(G), pd.concat(PR)
    W.to_csv(os.path.join(out, "trunks_through.tsv"), sep="\t", index=False)
    G.to_csv(os.path.join(out, "trunks_groups.tsv"), sep="\t", index=False)
    PR.to_csv(os.path.join(out, "trunks_group_pairs.tsv"), sep="\t", index=False)
    summ = dict(name=name, through=len(W), typed=len(Wt), anchor=anchor, column_um=sp, **{f"all_{k}": v for k, v in f.items()},
                **{f"typed_{k}": v for k, v in ft.items()}, **(extra or {}))
    pd.DataFrame([summ]).to_csv(os.path.join(out, "trunks_summary.tsv"), sep="\t", index=False)
    return summ


def typed(d):
    """root -> group of the run: shape clusters (c01 + c09 anchors = 'Mi1-like'), labeled lamina cells, T4 / T5"""
    H = pd.read_csv(os.path.join(d, "home_positions.tsv"), sep="\t")
    A = pd.read_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t")
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype=str).fillna("")
    g = {int(c): s for c, s in zip(C.id, C.set) if s in ("T4", "T5")}
    g.update(dict(zip(H.cell, H.group)))
    g.update({c: "Mi1-like" for c in A.cell})
    return g


def aedes(run):
    d = run_dir(run)
    cache = pickle.load(open(os.path.join(d, "trunks.pkl"), "rb"))
    P = TK.profiles(cache)
    P["id"] = P.root
    P["group"] = P.root.map(typed(d)).fillna("")
    P["area"] = P.area_um2
    P["trunk"] = (P.span >= TK.TRUNK["span"]) & (P.area_um2 >= TK.TRUNK["area"])
    P.to_csv(os.path.join(d, "trunks_profiles.tsv"), sep="\t", index=False)
    planes = [P[(P.depth == dep) & P.trunk] for dep in MID]
    W, n = through(planes)
    print(f"Aedes run {run}: profiles that cross the middle slab (depth {MID[1]}) {n['mid']:,}; found again one plane up {n['in_lo']:,}, one plane down "
          f"{n['in_hi']:,}, in both = THROUGH-TRUNKS {n['both']:,} ({n['both'] / n['mid']:.0%}); {n['both'] / TK.SIZE ** 2 * 40:.0f} per 40 um2 (one column's share)")
    Wf = W[W.group != ""].sort_values("area", ascending=False).drop_duplicates("id")
    # one trunk per typed cell: its thickest profile crossing the middle slab (a typed cell's trunk is known to go on,
    # so it need not be followed; following loses a third of them to branching in the neighbouring slabs)
    Wt = planes[1][planes[1].group != ""].sort_values("area", ascending=False).drop_duplicates("id")
    print(f"   typed cells with a trunk in the middle slab {len(Wt)}, of which followed through all three {len(Wf)}")
    Q = W[["p1", "p2"]].to_numpy(float)
    span = abs(cache["slabs"][MID[2]]["s"] - cache["slabs"][MID[0]]["s"])
    summ = report(W, Wt, f"Aedes medulla, depth {MID[1]}", "Mi1-like", {"all through-trunks": Q, "the typed trunks": Wt[["p1", "p2"]].to_numpy(float)}, d,
                  extra=dict(span_um=span), Wf=Wf)
    Wt.to_csv(os.path.join(d, "trunks_typed.tsv"), sep="\t", index=False)
    edges = np.arange(0, 15.01, 0.25)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    g_all = TK.pair_corr(Q, TK.SIZE / 2, edges)
    thick = W[W.area >= 0.3][["p1", "p2"]].to_numpy(float)
    g_thick = TK.pair_corr(thick, TK.SIZE / 2, edges)
    sel = [1, 3, 5, 7, 11, 15, 19, 23, 27, 31, 35, 39, 47, 55]
    f = lambda v: " ".join(f"{x:.2f}" for x in v)  # noqa: E731
    print("   ALL THROUGH-TRUNKS: pairs against chance, by distance (1 = no structure; bundles would give > 1 at short distances, then < 1)")
    print("     um        " + " ".join(f"{ctr[i]:4.1f}" for i in sel))
    print(f"     all ({len(Q):,})   " + f(g_all[sel]))
    print(f"     thick ({len(thick)}) " + f(g_thick[sel]))
    for lbl, pts in (("all through-trunks", Q), ("thick ones (>= 0.3 um2)", thick)):
        per = TK.periodic(pts, lam=np.arange(3.0, 10.01, 0.1), n_null=100, skip=(0, 90))
        print(f"   regular pattern? {lbl}: strongest period {per[0]:.1f} um at {per[1]:.0f} deg, strength {per[2]:.1f} (jittered points: 95% below {per[3]:.1f}; "
              f"as strong in {per[4]:.0%} of draws)")
    np.save(os.path.join(d, "trunks_paircorr.npy"), np.array([ctr, g_all, g_thick]))
    print(f"   written trunks_through.tsv, trunks_groups.tsv, trunks_group_pairs.tsv, trunks_summary.tsv in {d}")
    return summ


LAMINA = ["L1", "L2", "L3", "L4", "L5", "R7"]
DISTAL = 0.10


def bundles(run, cut=None):
    """the distal medulla (depth DISTAL): the axons from the lamina (L1-L5, R7) travel in tight bundles. Bundles =
    average-linkage clusters of their trunks, cut at the dip of their pair distances. Per bundle: which cell types;
    the bundles' spacing and regularity; where the other cell groups' trunks sit against the bundles.
    Writes trunks_bundles.tsv (one row per bundle), trunks_bundle_members.tsv"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import Delaunay
    d = run_dir(run)
    P = pd.read_csv(os.path.join(d, "trunks_profiles.tsv"), sep="\t")
    P["group"] = P.group.fillna("")
    g = P[(P.depth == DISTAL) & P.trunk]
    pool = g[["p1", "p2"]].to_numpy(float)
    one = g[g.group != ""].sort_values("area_um2", ascending=False).drop_duplicates("root")
    lam = one[one.group.isin(LAMINA)].reset_index(drop=True)
    Q = lam[["p1", "p2"]].to_numpy(float)
    dd = np.linalg.norm(Q[:, None] - Q[None], axis=2)[np.triu_indices(len(Q), 1)]
    h, ed = np.histogram(dd, bins=np.arange(0, 12.01, 0.25))
    ctr = 0.5 * (ed[1:] + ed[:-1])
    hs = gaussian_filter1d(h / np.maximum(ctr, 0.1), 1.5)            # pairs per unit area of the ring
    w = (ctr > 1.0) & (ctr < 5.5)
    dip = float(ctr[w][np.argmin(hs[w])])
    cut = cut or dip
    print(f"Aedes run {run}, depth {DISTAL}: {len(lam)} lamina-cell trunks ({lam.group.value_counts().to_dict()})")
    print("   pairs of lamina trunks per ring area, by distance (um: relative density): " + " ".join(f"{c:.1f}:{v / hs.max():.2f}" for c, v in zip(ctr[1::2], hs[1::2])))
    print(f"   fewest pairs at {dip:.2f} um -> bundles = average-linkage clusters cut at {cut:.2f} um")
    lab = fcluster(linkage(Q, "average"), cut, "distance")
    lam["bundle"] = lab
    B = lam.groupby("bundle").agg(p1=("p1", "mean"), p2=("p2", "mean"), n=("root", "size"), types=("group", lambda s: ",".join(sorted(s))),
                                  radius=("p1", "std")).reset_index()
    rad = lam.assign(r=np.hypot(lam.p1 - lam.bundle.map(B.set_index("bundle").p1), lam.p2 - lam.bundle.map(B.set_index("bundle").p2)))
    comp = pd.crosstab(lam.bundle, lam.group).reindex(columns=LAMINA, fill_value=0)
    inner = B[(np.abs(B.p1) < TK.SIZE / 2 - 3) & (np.abs(B.p2) < TK.SIZE / 2 - 3)]
    ci = comp.loc[inner.bundle]
    print(f"   {len(B)} bundles ({len(inner)} more than 3 um inside the patch); trunks per bundle: " + ", ".join(f"{k}: {v}" for k, v in B.n.value_counts().sort_index().items())
          + f"; a trunk sits {rad.r.median():.2f} um from its bundle's centre (90%: {rad.r.quantile(0.9):.2f})")
    print("   inner bundles by how many trunks of each type they hold (0 / 1 / 2+):")
    for t in LAMINA:
        print(f"      {t}: {int((ci[t] == 0).sum()):3d} / {int((ci[t] == 1).sum()):3d} / {int((ci[t] >= 2).sum()):3d}")
    l15 = ci[["L1", "L2", "L3", "L4", "L5"]]
    print(f"   inner bundles with exactly one each of L1-L5: {int((l15 == 1).all(axis=1).sum())}; with at most one of each type: {int((ci <= 1).all(axis=1).sum())} "
          f"of {len(ci)}; with >= 3 different types: {int(((ci > 0).sum(axis=1) >= 3).sum())}")
    big = B[B.n >= 3]
    C = big[["p1", "p2"]].to_numpy(float)
    nn = cKDTree(C).query(C, k=2)[0][:, 1]
    rng = np.random.default_rng(0)
    nul = []
    for _ in range(1000):
        R = pool[rng.choice(len(pool), len(C), replace=False)]
        x = cKDTree(R).query(R, k=2)[0][:, 1]
        nul.append(x.mean() / x.std())
    sp = spacing_of(C)
    tri = Delaunay(C)
    deg = np.zeros(len(C), int)
    for s in tri.simplices:
        deg[s] += 1
    hull = set(tri.convex_hull.ravel().tolist())
    insd = np.array([i not in hull for i in range(len(C))])
    nbr = [set() for _ in C]
    for s in tri.simplices:
        for i in s:
            nbr[i].update(int(j) for j in s if j != i)
    nb_n = np.array([len(x) for x in nbr])
    per = TK.periodic(C, lam=np.arange(3.0, 10.01, 0.1), n_null=300, sigma=2.0)
    print(f"   BUNDLES AS COLUMNS: {len(C)} bundles of >= 3 trunks; nearest bundle {np.median(nn):.2f} um (10-90%: {np.percentile(nn, 10):.2f}-{np.percentile(nn, 90):.2f}); "
          f"regularity {nn.mean() / nn.std():.1f} (random positions {np.median(nul):.1f}; as regular in {np.mean(np.array(nul) >= nn.mean() / nn.std()):.1%}); "
          f"spacing from their density {sp:.2f} um; inner bundles with 6 neighbours {np.mean(nb_n[insd] == 6):.0%} (5-7: {np.mean((nb_n[insd] >= 5) & (nb_n[insd] <= 7)):.0%})")
    print(f"   regular pattern of the bundles: strongest period {per[0]:.1f} um at {per[1]:.0f} deg, strength {per[2]:.1f} (jittered by 2 um: 95% below {per[3]:.1f}; "
          f"as strong in {per[4]:.1%}); a hexagonal grid of spacing {sp:.1f} um has rows {sp * 0.866:.1f} um apart")
    print("   OTHER CELL GROUPS against the bundles (distance of a trunk to the nearest bundle centre; chance = as many trunks drawn from all trunk-like profiles):")
    tr = cKDTree(C)
    rows = []
    for k, s in one[~one.group.isin(LAMINA)].groupby("group"):
        if len(s) < 10:
            continue
        q = s[["p1", "p2"]].to_numpy(float)
        dq, jq = tr.query(q)
        nu = np.array([np.median(tr.query(pool[rng.choice(len(pool), len(q), replace=False)])[0]) for _ in range(500)])
        near = jq[dq <= 0.5 * sp]
        cnt = np.bincount(near, minlength=len(C))
        rows.append(dict(group=k, n=len(q), to_bundle_um=float(np.median(dq)), chance_um=float(np.median(nu)), p_closer=float((nu <= np.median(dq)).mean()),
                         p_farther=float((nu >= np.median(dq)).mean()), bundles_with_0=int((cnt == 0).sum()), with_1=int((cnt == 1).sum()), with_2plus=int((cnt >= 2).sum())))
    print("   " + pd.DataFrame(rows).round(2).to_string(index=False).replace("\n", "\n   "))
    B.assign(**{t: B.bundle.map(comp[t]) for t in LAMINA}).to_csv(os.path.join(d, "trunks_bundles.tsv"), sep="\t", index=False)
    lam.to_csv(os.path.join(d, "trunks_bundle_members.tsv"), sep="\t", index=False)
    print(f"   written trunks_bundles.tsv, trunks_bundle_members.tsv in {d}")


# ------------------------------------------------------------------ fly
def fly_planes():
    """the fly's three planes from the skeletons: every crossing of every skeleton (id, group, p1, p2, area)"""
    import ct1_terminals as CT
    d = run_dir("fly")
    F, H = TK.fly_homes()
    cache = pickle.load(open(os.path.join(d, "trunk_skels.pkl"), "rb"))
    S = pd.read_parquet(os.path.join(d, "sites.parquet"))
    S = S[S.reg == "ME"] if "reg" in S.columns else S[S.roi == "ME"]
    S = S.sample(min(len(S), 300000), random_state=0)
    dep = F.depth(S[["x", "y", "z"]].to_numpy(float))[0]
    h, ed = np.histogram(dep, bins=np.arange(0.0, 1.0001, 0.05))
    ctr = 0.5 * (ed[1:] + ed[:-1])
    w = (ctr > 0.3) & (ctr < 0.9)
    d0 = float(ctr[w][np.argmin(h[w])])
    print("fly medulla synapse sites of the sampled cells by depth (share per 0.05): " + " ".join(f"{x:.3f}" for x in h / h.sum()))
    c = CT.slide(F, cache["centre"][None], d0)[0]
    a = F.normal(c[None])[0]
    e1 = np.cross(a, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    typ = dict(zip(H.cell, H.type))
    hexes = {int(r.cell): (int(r.hex1), int(r.hex2)) for r in H.itertuples()}
    planes = []
    for s in (-DZ, 0.0, DZ):
        rows = []
        for cell, sk in cache["skel"].items():
            N = sk[["x", "y", "z"]].to_numpy(float)
            idx = pd.Series(np.arange(len(sk)), index=sk.node.to_numpy())
            par = idx.reindex(sk.parent.to_numpy()).to_numpy()
            ok = ~np.isnan(par)
            i, j = np.where(ok)[0], par[ok].astype(int)
            hh = (N - c) @ a - s
            x = np.where(hh[i] * hh[j] < 0)[0]
            for k in x:
                t = hh[i[k]] / (hh[i[k]] - hh[j[k]])
                pt = N[i[k]] + t * (N[j[k]] - N[i[k]]) - c
                r = 0.5 * (sk.radius.to_numpy()[i[k]] + sk.radius.to_numpy()[j[k]])
                rows.append(dict(id=int(cell), group=typ.get(cell, ""), p1=float(pt @ e1), p2=float(pt @ e2), area=float(np.pi * r * r)))
        planes.append(pd.DataFrame(rows))
    print(f"fly planes at depth {d0:.2f} (the fewest synapses between 0.3 and 0.9), {DZ:.0f} um apart; {len(cache['skel'])} skeletons; crossings per plane: "
          + ", ".join(str(len(p)) for p in planes))
    return planes, hexes, d0


def fly():
    d = run_dir("fly")
    planes, hexes, d0 = fly_planes()
    W, n = through(planes)
    print(f"fly: crossings of the middle plane {n['mid']:,}; found in both outer planes = THROUGH-TRUNKS {n['both']:,} ({n['both'] / n['mid']:.0%})")
    Wt = W[W.group != ""].sort_values("area", ascending=False).drop_duplicates("id")
    Wt = Wt[np.hypot(Wt.p1, Wt.p2) <= TK.FLY_R]
    W = W[np.hypot(W.p1, W.p2) <= TK.FLY_R]
    summ = report(W, Wt, f"fly medulla, depth {d0:.2f}", "Mi1", {"the typed trunks": Wt[["p1", "p2"]].to_numpy(float)}, d, extra=dict(span_um=2 * DZ, depth=d0))
    Wt.to_csv(os.path.join(d, "trunks_typed.tsv"), sep="\t", index=False)
    # the published columns: is the nearest trunk of another type from the same column?
    Q = Wt[["p1", "p2"]].to_numpy(float)
    hx = np.array([hexes[i] for i in Wt.id])
    gg = Wt.group.to_numpy()
    same, dist_own = [], []
    mi = {tuple(h_): q for h_, q, g_ in zip(hx, Q, gg) if g_ == "Mi1"}
    for g_ in sorted(set(gg)):
        if g_ == "Mi1":
            continue
        m = gg == g_
        for q, h_ in zip(Q[m], hx[m]):
            if tuple(h_) in mi:
                dist_own.append(np.linalg.norm(q - mi[tuple(h_)]))
                dd = {k: np.linalg.norm(q - v) for k, v in mi.items()}
                same.append(min(dd, key=dd.get) == tuple(h_))
    # power check: what would the tests say if the fly's labels were as rough as shape clusters?
    rng = np.random.default_rng(1)
    pool = Wt[["p1", "p2"]].to_numpy(float)
    merged = Wt.assign(group=Wt.group.map({"Mi1": "Mi1+Tm1", "Tm1": "Mi1+Tm1", "Tm2": "Tm2+Tm9", "Tm9": "Tm2+Tm9", "Mi4": "Mi4+Mi9", "Mi9": "Mi4+Mi9",
                                           "C3": "C3+Tm20", "Tm20": "C3+Tm20"}))
    types = sorted(Wt.group.unique())
    rows = []
    for lbl, T in [("as published", Wt), ("two types merged into each group", merged)] + [
            (f"{int(sw * 100)}% of the labels wrong, {int(dr * 100)}% of the cells missing",
             Wt.assign(group=np.where(rng.random(len(Wt)) < sw, rng.choice(types, len(Wt)), Wt.group))[rng.random(len(Wt)) >= dr])
            for sw, dr in ((0.15, 0.25), (0.3, 0.25), (0.5, 0.25))]:
        g, p = group_tests(T, pool, n_null=300), pair_tests(T, pool, n_null=150)
        rows.append(dict(fly_labels=lbl, groups=len(g), cells_per_group=int(g.n.median()), regularity=g.regularity.median(), groups_spread_out=int((g.regularity_p < 0.05).sum()),
                         close_pairs_4um=int(g.pairs_4um.sum()), chance_4um=g.null_4um.sum(), other_group_ratio=p.ratio.median(), pairs_closer=int((p.p_closer < 0.05).sum()),
                         pairs_offset=int((p.p_scatter < 0.05).sum()), pairs=len(p)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(d, "trunks_power.tsv"), sep="\t", index=False)
    print("   POWER CHECK (the same tests on the fly with rougher labels):")
    print("   " + D.round(2).to_string(index=False).replace("\n", "\n   "))
    print(f"   published columns: a trunk is {np.median(dist_own):.2f} um from the Mi1 trunk of its own column (90%: {np.percentile(dist_own, 90):.2f}); the nearest Mi1 "
          f"trunk is its own column's for {np.mean(same):.0%} of {len(same)} cells")
    print(f"   written trunks_through.tsv, trunks_groups.tsv, trunks_group_pairs.tsv, trunks_summary.tsv in {d}")
    return summ


# ------------------------------------------------------------------ figure and page
def radial(T, sp, window, edges, same, n_null=200, seed=0):
    """pairs of trunks of the same group (same=True) or of different groups by distance (column spacings), relative
    to as many trunks at uniform random positions in the window, ('square', half side um) or ('disc', radius um):
    1 = no structure, < 1 = they keep apart, > 1 = they sit together. The window's edges cancel out"""
    g = T.group.to_numpy()
    eq = g[:, None] == g[None]
    m = (eq if same else ~eq) & ~np.eye(len(g), dtype=bool)

    def count(Q):
        return np.histogram(np.linalg.norm(Q[:, None] - Q[None], axis=2)[m], bins=edges)[0].astype(float)

    ob = count(T[["p1", "p2"]].to_numpy(float) / sp)
    rng = np.random.default_rng(seed)
    nul = np.zeros(len(edges) - 1)
    for _ in range(n_null):
        if window[0] == "square":
            R = rng.uniform(-window[1], window[1], (len(g), 2))
        else:
            r, t = window[1] * np.sqrt(rng.random(len(g))), rng.uniform(0, 2 * np.pi, len(g))
            R = np.c_[r * np.cos(t), r * np.sin(t)]
        nul += count(R / sp)
    return ob / np.maximum(nul / n_null, 1e-9)


def page(run, min_n=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    da, df = run_dir(run), run_dir("fly")
    sets = {}
    for key, d in (("fly", df), ("aedes", da)):
        W = pd.read_csv(os.path.join(d, "trunks_through.tsv"), sep="\t")
        S = pd.read_csv(os.path.join(d, "trunks_summary.tsv"), sep="\t").iloc[0]
        Wt = pd.read_csv(os.path.join(d, "trunks_typed.tsv"), sep="\t")
        keep = [g for g, n in Wt.group.value_counts().items() if n >= min_n][:8]
        sets[key] = (W, Wt[Wt.group.isin(keep)].reset_index(drop=True), keep, float(S.column_um))
    fig_, ax = plt.subplots(2, 2, figsize=(16, 14.5))
    for q, key, name in ((ax[0, 0], "fly", "Fly (Drosophila): skeleton trunks, 8 published cell types"),
                         (ax[0, 1], "aedes", "Aedes: trunks from segmentation cross-sections, shape clusters")):
        W, Wt, keep, sp = sets[key]
        if key == "aedes":
            q.scatter(W.p1, W.p2, s=6, c="#c8c8c8", lw=0, label=f"every fiber followed through 3 planes ({len(W):,})")
        for g, col in zip(keep, OKABE):
            s = Wt[Wt.group == g]
            q.scatter(s.p1, s.p2, s=55, c=col, edgecolors="#000000", linewidths=0.4, label=f"{g} ({len(s)})")
        q.set_aspect("equal")
        q.set_xlabel("um")
        q.set_ylabel("um")
        q.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
        q.set_title(f"{name}\nmain trunks crossing the middle of the medulla (one column = ~{sp:.1f} um)", fontsize=11, loc="left")
    edges = np.arange(0, 2.51, 1 / 6)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    Wf, Wtf, keepf, spf = sets["fly"]
    rng = np.random.default_rng(1)
    rough = Wtf.assign(group=np.where(rng.random(len(Wtf)) < 0.3, rng.choice(keepf, len(Wtf)), Wtf.group))[rng.random(len(Wtf)) >= 0.25].reset_index(drop=True)
    lines = [("fly, published types", Wtf, spf, ("disc", TK.FLY_R), "#0072B2", "-", 2.4),
             ("fly, 30% of labels wrong + 25% of cells missing", rough, spf, ("disc", TK.FLY_R), "#56B4E9", "--", 1.8),
             ("Aedes, shape clusters", sets["aedes"][1], sets["aedes"][3], ("square", TK.SIZE / 2), "#D55E00", "-", 2.4)]
    for q, same, ttl in ((ax[1, 0], True, "Trunks of the SAME cell group: do they keep apart (one per column)?\nbelow 1 at short distances = they keep apart"),
                         (ax[1, 1], False, "Trunks of DIFFERENT cell groups: do they sit together (a shared column)?\nabove 1 at short distances = they sit together")):
        for lbl, T, sp, win, col, ls, lw in lines:
            q.plot(ctr, radial(T, sp, win, edges, same), color=col, ls=ls, lw=lw, label=lbl)
        q.axhline(1, color="#888888", lw=0.8)
        q.set_ylim(0, None)
        q.set_xlim(0, 2.5)
        q.set_xlabel("distance between two trunks (column spacings)")
        q.set_ylabel("pairs relative to chance (1 = no structure)")
        q.set_title(ttl, fontsize=11, loc="left")
        q.legend(frameon=False, fontsize=9)
        q.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    p = os.path.join(da, "trunks.png")
    plt.savefig(p, dpi=90)
    print(f"written {p}")
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    html = ("<!doctype html><meta charset='utf-8'><title>Columns from main trunks</title>"
            "<body style='font-family:Helvetica,Arial,sans-serif;max-width:1500px;margin:24px auto;line-height:1.45'>"
            "<h1>Columns from main trunks: fly against Aedes</h1>"
            "<p>A main trunk is the thickest fiber of a cell where it crosses the synapse-poor layer in the middle of the "
            "medulla, cut across the column axis. Top: where the trunks cross. Bottom: how often two trunks sit a given "
            "distance apart, relative to chance. The dashed line is the fly with its labels made as rough as shape clusters "
            "may be.</p>"
            f"<img src='data:image/png;base64,{b64}' style='max-width:100%'></body>")
    hp = os.path.join(da, "trunks.html")
    open(hp, "w").write(html)
    print(f"written {hp}")


if __name__ == "__main__":
    a_ = sys.argv[1:]
    if len(a_) == 2 and a_[0] == "aedes":
        aedes(a_[1])
    elif a_ == ["fly"]:
        fly()
    elif len(a_) == 2 and a_[0] == "bundles":
        bundles(a_[1])
    elif len(a_) == 2 and a_[0] == "page":
        page(a_[1])
    else:
        sys.exit(__doc__)
