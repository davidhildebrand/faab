"""Do the T4/T5 subtype groups differ in dendrite direction? (David 2026-12-29: "push harder on the T4/T5 subtypes if
we have a way to confirm the groups by dendrite direction".) Joins the newest dendrite table
(figures/t4t5/*_t4t5ld_dendrites.tsv: 'bangle' = the branch direction in the local frame of the dendrite layer, the
measure that separates T4a-d / T5a-d in the fly; never the centroid - base 'angle') with the per-cell subtype calls
(CALLS.tsv: local_group L1-L4 = a / b / c / d-like for cells within 8 columns of the PR group 1 axis, depth_class for
all). T4 and T5 separately (their frames differ). Directions are compared INSIDE the local patch only (the frame turns
with position). Reports per group the circular mean and resultant length, the angles between groups, how well direction
alone tells the groups apart (cross-validated, vs shuffled labels), and whether the deep cells' directions fall into
two opposite lobes (c vs d). No network. Usage: t4t5_direction_by_subtype.py CALLS.tsv [MIN_NODES=3]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
calls = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str}).drop_duplicates("root")
MIN_NODES = int(sys.argv[2]) if len(sys.argv) > 2 else 3
D = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_dendrites.tsv")))[-1], sep="\t", dtype={"root": str})
C = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_cells.tsv")))[-1], sep="\t", dtype=str)
print(f"dendrite table {len(D)} cells; with a branch direction {int((D.blen > 0).sum())}; dendrite skeleton nodes reached, "
      f"25 / 50 / 75%: {D.n_den_nodes.quantile([.25, .5, .75]).tolist()}")
D = D.merge(calls[["root", "local_group", "depth_class", "below", "dist_cols"]], on="root", how="left")
print(f"cells with a subtype call joined by root: local group {int(D.local_group.notna().sum())}, depth class {int(D.depth_class.notna().sum())}")
D["g"] = D.local_group.map({"L1": "a", "L2": "b", "L3": "c", "L4": "d"})
ok = (D.blen > 0) & (D.n_den_nodes >= MIN_NODES)
rng = np.random.default_rng(0)


def circ(a):
    a = np.radians(np.asarray(a, float))
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))), float(np.hypot(np.sin(a).mean(), np.cos(a).mean()))


def cv_acc(X, y, k=5, seed=0):
    """nearest-centroid on unit vectors (mean direction per class), k-fold"""
    idx = np.random.default_rng(seed).permutation(len(y))
    hit = 0
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        cls = np.unique(y[tr])
        M = np.array([X[tr][y[tr] == c].mean(0) for c in cls])
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
        hit += (cls[np.argmax(X[te] @ M.T, axis=1)] == y[te]).sum()
    return hit / len(y)


for t in ("T4", "T5"):
    q = D[ok & (D.type == t) & D.g.notna()].copy()
    print(f"\n===== {t}: {len(q)} cells in the local patch with a group and a branch direction (>= {MIN_NODES} dendrite nodes) =====")
    means = {}
    for g, x in q.groupby("g"):
        m, R = circ(x.bangle)
        means[g] = m
        # strength of the group's own axis: R of doubled angles (bimodal along an axis) for comparison
        _, R2 = circ(2 * x.bangle)
        print(f"   {g}-like: n {len(x):4d}; mean direction {m:7.1f} deg, resultant length R {R:.2f} (0 = no preferred direction, 1 = all the same); "
              f"axial R {R2:.2f}; depth below the first layer median {x.below.median():.1f} um")
    gs = sorted(means)
    print("   angle between group means (deg): " + "; ".join(
        f"{a}-{b} {abs((means[a] - means[b] + 180) % 360 - 180):.0f}" for i, a in enumerate(gs) for b in gs[i + 1:]))
    X = np.c_[np.cos(np.radians(q.bangle)), np.sin(np.radians(q.bangle))]
    y = q.g.to_numpy()
    acc = cv_acc(X, y)
    null = [cv_acc(X, rng.permutation(y), seed=s_) for s_ in range(200)]
    print(f"   direction alone predicts the group: {acc:.0%} correct (4 groups; shuffled labels {np.mean(null):.0%}, 95th percentile {np.percentile(null, 95):.0%})")
    for a, b in (("a", "b"), ("c", "d"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")):
        m = np.isin(y, [a, b])
        if m.sum() >= 20 and len(set(y[m])) == 2:
            ac = cv_acc(X[m], y[m])
            nl = [cv_acc(X[m], rng.permutation(y[m]), seed=s_) for s_ in range(200)]
            print(f"      {a} vs {b}: {ac:.0%} correct (n {int(m.sum())}; shuffled {np.mean(nl):.0%}, 95th {np.percentile(nl, 95):.0%})")
    # the deep cells (c + d): two opposite lobes?
    deep = q[q.g.isin(["c", "d"])]
    if len(deep) >= 20:
        h = np.histogram((deep.bangle + 180) % 360 - 180, np.arange(-180, 181, 30))[0]
        print(f"   deep cells (c + d), directions in 30-degree bins from -180: {h.tolist()}")
        for g in ("c", "d"):
            x = deep[deep.g == g]
            print(f"      {g}-like in the same bins: {np.histogram((x.bangle + 180) % 360 - 180, np.arange(-180, 181, 30))[0].tolist()}")
    for g in ("a", "b"):
        x = q[q.g == g]
        print(f"      {g}-like in the same bins: {np.histogram((x.bangle + 180) % 360 - 180, np.arange(-180, 181, 30))[0].tolist()}")
    # direction vs depth among all cells of the patch with a depth (no group needed)
    p = D[ok & (D.type == t) & D.below.notna() & (D.dist_cols <= 8)]
    if len(p) > 50:
        print(f"   all {len(p)} patch cells by depth below the first layer: mean direction (R, n)")
        for lo, hi in ((-5, 1.5), (1.5, 6), (6, 10), (10, 13), (13, 25)):
            x = p[(p.below >= lo) & (p.below < hi)]
            if len(x) >= 8:
                m, R = circ(x.bangle)
                print(f"      {lo:5.1f} to {hi:4.1f} um: {m:7.1f} deg (R {R:.2f}, n {len(x)})")
q = D[ok & D.g.notna()]
q[["root", "type", "g", "bangle", "blen", "n_den_nodes", "below", "dist_cols"]].to_csv(
    "/Users/davidh/Data/Vibe/FAAB/tmp/t4t5_direction_by_subtype.tsv", sep="\t", index=False)
