"""Fly positive control for 'depth below the a-layer': the 480 typed fly T4a-d / T5a-d (cached LOP output positions,
um). Landmark as in Aedes = LOP outputs onto partners fed >= 80% by one partner cluster (here: by the T4a / T5a cells),
fitted as a curved surface (local quadratics on anchors 4 um apart); each cell's median depth below it along the local
normal (normal oriented so that most LOP outputs lie below). Does the depth separate a / b / c / d? No network."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

d = "/Users/davidh/Data/Vibe/FAAB/faab/figures/motion/fly/"
O = pd.read_parquet(d + "t45_out.parquet")
O = O[O.reg == "LOP"].copy()
O["letter"] = O.pre_type.str[-1]
P = O[["x", "y", "z"]].to_numpy(float)
t = O.groupby(["post", "letter"]).size().unstack(fill_value=0)
ncell = O.groupby("post").pre.nunique()
a_part = t.index[(t["a"] / t.sum(1) >= 0.8) & (ncell.reindex(t.index) >= 10)]
A = O[O.post.isin(a_part)][["x", "y", "z"]].to_numpy(float)
print(f"fly landmark: {len(a_part)} partners fed >= 80% by T4a / T5a, {len(A):,} synapses; all LOP outputs {len(P):,}")
tree_a, tree_all = cKDTree(A), cKDTree(P)
taken, anchors = np.zeros(len(A), bool), []
for i in np.random.default_rng(0).permutation(len(A)):
    if not taken[i]:
        anchors.append(i)
        taken[tree_a.query_ball_point(A[i], 4.0)] = True
fits = []
for i in anchors:
    q = A[tree_a.query_ball_point(A[i], 14.0)]
    if len(q) < 40:
        continue
    c = q.mean(0)
    w, v = np.linalg.eigh(np.cov((q - c).T))
    n = v[:, 0]
    near = P[tree_all.query_ball_point(c, 14.0)]
    if np.median((near - c) @ n) > 0:  # most outputs lie BELOW the a-layer: n points up, away from them
        n = -n
    e1, e2 = v[:, 2], np.cross(n, v[:, 2])
    L = (q - c) @ np.c_[e1, e2, n]
    D = np.c_[np.ones(len(L)), L[:, 0], L[:, 1], L[:, 0] ** 2, L[:, 0] * L[:, 1], L[:, 1] ** 2]
    co = np.linalg.lstsq(D, L[:, 2], rcond=None)[0]
    res = L[:, 2] - D @ co
    keep = np.abs(res) < 2.5 * res.std()
    co = np.linalg.lstsq(D[keep], L[keep, 2], rcond=None)[0]
    fits.append((c, e1, e2, n, co, (L[keep, 2] - D[keep] @ co).std()))
print(f"  {len(fits)} local surface fits; landmark residual median SD {np.median([f[5] for f in fits]):.2f} um")
ft = cKDTree(np.array([f[0] for f in fits]))
dd, jj = ft.query(P)
below = np.full(len(P), np.nan)
for k in np.unique(jj):
    m = np.flatnonzero((jj == k) & (dd < 40.0))
    if len(m):
        c, e1, e2, n, co, _ = fits[k]
        Lq = (P[m] - c) @ np.c_[e1, e2, n]
        Dq = np.c_[np.ones(len(Lq)), Lq[:, 0], Lq[:, 1], Lq[:, 0] ** 2, Lq[:, 0] * Lq[:, 1], Lq[:, 1] ** 2]
        val = -(Lq[:, 2] - Dq @ co)
        val[np.hypot(Lq[:, 0], Lq[:, 1]) > 10.0] = np.nan  # SIDEWAYS distance to the anchor, not 3D: deep layers stay in
        below[m] = val
O["below"] = below
print(f"  LOP outputs with a depth: {np.isfinite(below).mean():.0%}")
cell = O.groupby("pre").agg(below=("below", "median"), n=("below", lambda s: s.notna().sum()),
                            iqr=("below", lambda s: np.nanpercentile(s, 75) - np.nanpercentile(s, 25) if s.notna().sum() >= 5 else np.nan),
                            type=("pre_type", "first"))
cell = cell[cell.n >= 5]
print(f"  cells with a depth: {len(cell)} of 480; per-cell spread (IQR) median {cell.iqr.median():.1f} um")
for ty, s in cell.groupby("type").below:
    print(f"    {ty}: n {len(s):3d}, depth below a 10 / 25 / 50 / 75 / 90% = {s.quantile([.1, .25, .5, .75, .9]).round(1).tolist()} um")
h, _ = np.histogram(cell.below, bins=np.arange(-3, 32, 1.0))
print("  all cells, 1 um bins from -3: " + " ".join(str(x) for x in h))
# how well does depth alone name the letter? nearest of the four letter medians
med = cell.groupby(cell.type.str[-1]).below.median()
guess = cell.below.apply(lambda x: (med - x).abs().idxmin())
ct = pd.crosstab(cell.type.str[-1], guess)
print(f"  letter from depth alone (nearest letter median {med.round(1).to_dict()}): right for {(guess == cell.type.str[-1]).mean():.0%}")
print(ct.to_string())
