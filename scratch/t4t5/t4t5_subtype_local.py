"""T4/T5 subtypes LOCALLY around the home column (a global grouping by wide-field partners mixes subtype with place:
tmp/t4t5_subtype_diag.py). Cells: census cells within RADIUS columns of the home column. Features: per-cell fractions
of LOP_R outputs onto every partner fed by >= MINFAN patch cells, L2-normalized; k-means k = 2..8 (cosine silhouette),
stability over random halves of the partners; K clusters, per cluster T4 / T5 counts (a subtype should hold about one
T4 and one T5 per column, so four groups of similar size) and DEPTH BELOW THE a-LAYER: the lobula-side layer is the
one clean landmark (synapses onto partners fed >= 80% by the global a-like cells), fitted as a curved surface (local
quadratics on anchors 4 um apart), every LOP output measured against it along the local normal (um, positive =
farther from the lobula). No network. Usage: t4t5_subtype_local.py BOOK.xlsx CALLS.tsv [RADIUS] [MINFAN] [K]"""
import glob
import os
import re
import sys

import numpy as np
import openpyxl
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
book, calls = sys.argv[1], sys.argv[2]
RADIUS = float(sys.argv[3]) if len(sys.argv) > 3 else 8
MINFAN = int(sys.argv[4]) if len(sys.argv) > 4 else 5
K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
newest = lambda tag: sorted(glob.glob(os.path.join(OUT, f"*_t4t5ld_{tag}")))[-1]  # noqa: E731
out = pd.read_parquet(newest("out.parquet"))
C = pd.read_csv(newest("cells.tsv"), sep="\t", dtype=str).fillna("")
G = pd.read_csv(calls, sep="\t", dtype={"root": str})
pl = np.load(newest("lop_planes.npz"))
stamp = os.path.basename(newest("out.parquet"))[:19]
typ = dict(zip(C.root, C.type))
lop = out[out.region == "LOP_R"].copy()
lop["pre"] = lop.pre_root.astype(str)
P = lop[["x", "y", "z"]].to_numpy(float)

# ---- the a-layer surface
ga = dict(zip(G.root, G.subtype))
lop["g"] = lop.pre.map(ga)
t = lop.dropna(subset=["g"]).groupby(["post_root", "g"]).size().unstack(fill_value=0)
ncell = lop.dropna(subset=["g"]).groupby("post_root").pre.nunique()
a_part = t.index[(t.get("a", 0) / t.sum(1) >= 0.8) & (ncell.reindex(t.index) >= 20)]
A = lop[lop.post_root.isin(a_part)][["x", "y", "z"]].to_numpy(float)
print(f"a-layer landmark: {len(a_part)} partners fed >= 80% by the global a-like cells, {len(A):,} synapses")
tree_a = cKDTree(A)
taken, anchors = np.zeros(len(A), bool), []
for i in np.random.default_rng(0).permutation(len(A)):
    if not taken[i]:
        anchors.append(i)
        taken[tree_a.query_ball_point(A[i], 4.0)] = True
big_tree = cKDTree(pl["C"])
fits = []
for i in anchors:
    q = A[tree_a.query_ball_point(A[i], 14.0)]
    if len(q) < 40:
        continue
    c = q.mean(0)
    w, v = np.linalg.eigh(np.cov((q - c).T))
    n = v[:, 0]
    if n @ pl["N"][big_tree.query(c)[1]] < 0:
        n = -n
    e1, e2 = v[:, 2], np.cross(n, v[:, 2])
    L = (q - c) @ np.c_[e1, e2, n]
    D = np.c_[np.ones(len(L)), L[:, 0], L[:, 1], L[:, 0] ** 2, L[:, 0] * L[:, 1], L[:, 1] ** 2]
    co = np.linalg.lstsq(D, L[:, 2], rcond=None)[0]
    res = L[:, 2] - D @ co
    keep = np.abs(res) < 2.5 * res.std()
    co = np.linalg.lstsq(D[keep], L[keep, 2], rcond=None)[0]
    fits.append((c, e1, e2, n, co, (L[keep, 2] - D[keep] @ co).std()))
FC = np.array([f[0] for f in fits])
print(f"  {len(fits)} local surface fits; residual of the landmark synapses around the surface: median SD "
      f"{np.median([f[5] for f in fits]):.2f} um (the layer's own thickness + noise)")
ft = cKDTree(FC)
dd, jj = ft.query(P)
below = np.full(len(P), np.nan)
for k in np.unique(jj):
    m = np.flatnonzero((jj == k) & (dd < 40.0))
    if not len(m):
        continue
    c, e1, e2, n, co, _ = fits[k]
    Lq = (P[m] - c) @ np.c_[e1, e2, n]
    Dq = np.c_[np.ones(len(Lq)), Lq[:, 0], Lq[:, 1], Lq[:, 0] ** 2, Lq[:, 0] * Lq[:, 1], Lq[:, 1] ** 2]
    val = -(Lq[:, 2] - Dq @ co)
    val[np.hypot(Lq[:, 0], Lq[:, 1]) > 10.0] = np.nan  # SIDEWAYS distance to the anchor, not 3D (a 3D cut-off at 10 um
    below[m] = val                                      # truncated the deep layers: found on the fly control)
lop["below"] = below
print(f"  LOP outputs with a depth below the a-layer: {np.isfinite(below).mean():.0%}; all outputs: 5 / 25 / 50 / 75 / 95% = "
      f"{np.nanpercentile(below, [5, 25, 50, 75, 95]).round(1).tolist()} um")
cell = lop.groupby("pre").agg(below=("below", "median"), below_iqr=("below", lambda s: np.nanpercentile(s, 75) - np.nanpercentile(s, 25)
                                                                  if s.notna().sum() >= 5 else np.nan), n_lop=("below", "size"))
print(f"  per cell: spread (IQR) of its own outputs' depth, median {cell.below_iqr.median():.1f} um")
h, edges = np.histogram(cell.below.dropna(), bins=np.arange(-3, 20.5, 0.5))
print("  all census cells, median depth below the a-layer, 0.5 um bins from -3: " + " ".join(str(x) for x in h))
for g in "abcd":
    s = cell.below.reindex(G[G.subtype == g].root).dropna()
    print(f"    global {g}-like cells: {s.quantile([.1, .25, .5, .75, .9]).round(1).tolist()} um")

# ---- the home patch
ID = re.compile(r"\d{18}")
wb = openpyxl.load_workbook(book)
dist, head = {}, None
for row in wb["T4T5s"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if "root_id_curr" in v and head is None:
        head = {h_: i for i, h_ in enumerate(v) if h_}
        dcol = next(i for h_, i in head.items() if h_.startswith("distance from PR group 1"))
    elif head and ID.fullmatch(v[head["root_id_orig"]] or ""):
        try:
            dist[v[head["root_id_curr"]] or v[head["root_id_orig"]]] = float(v[dcol])
        except (ValueError, IndexError):
            pass
targets, head = [], None
for row in wb["PRg1toT4T5"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if v[0] == "hop" and head is None:
        head = {h_: i for i, h_ in enumerate(v) if h_}
    elif head and v[0] == "PR+3":
        targets.append(v[head["root_id_curr"]] or v[head["root_id_orig"]])
patch = [r for r in C.root if dist.get(r, 99) <= RADIUS]
print(f"\nhome patch: {len(patch)} census cells within {RADIUS:g} columns ({pd.Series(patch).map(typ).value_counts().to_dict()}); "
      f"targets inside {sum(t_ in patch for t_ in targets)} of {len(targets)}")
lp = lop[lop.pre.isin(patch)]
fan = lp.groupby("post_root").pre.nunique()
keep = fan[fan >= MINFAN].index
e = lp[lp.post_root.isin(keep)].groupby(["pre", "post_root"]).size().rename("n").reset_index()
M = e.pivot_table(index="pre", columns="post_root", values="n", fill_value=0)
M = M[M.sum(1) >= 10]
X = M.to_numpy(float)
X = X / np.linalg.norm(X, axis=1, keepdims=True)
print(f"partners fed by >= {MINFAN} patch cells: {len(keep)} ({lp.post_root.isin(keep).mean():.0%} of the patch's LOP outputs); "
      f"cells with >= 10 such outputs: {len(M)}; median such outputs per cell {int(M.sum(1).median())}")
rng = np.random.default_rng(0)
for k in range(2, 9):
    lab = KMeans(k, n_init=20, random_state=0).fit_predict(X)
    hv = []
    for _ in range(6):
        cols = rng.random(X.shape[1]) < 0.5
        a, b = X[:, cols], X[:, ~cols]
        ok = (np.linalg.norm(a, axis=1) > 0) & (np.linalg.norm(b, axis=1) > 0)
        a, b = a[ok] / np.linalg.norm(a[ok], axis=1, keepdims=True), b[ok] / np.linalg.norm(b[ok], axis=1, keepdims=True)
        hv.append(adjusted_rand_score(KMeans(k, n_init=5, random_state=0).fit_predict(a), KMeans(k, n_init=5, random_state=0).fit_predict(b)))
    sizes = np.sort(np.bincount(lab))[::-1]
    print(f"  k = {k}: silhouette {silhouette_score(X, lab, metric='cosine'):.3f}; two random halves of the partners agree "
          f"ARI {np.mean(hv):.2f}; sizes {sizes.tolist()}")
km = KMeans(K, n_init=30, random_state=0).fit(X)
lab = km.labels_
cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
S = np.sort(X @ cen.T, axis=1)
Q = pd.DataFrame(dict(root=M.index, cl=lab, margin=S[:, -1] - S[:, -2], n_used=M.sum(1).to_numpy()))
Q["type"], Q["dist_cols"] = Q.root.map(typ), Q.root.map(dist)
Q["below"], Q["below_iqr"] = Q.root.map(cell.below), Q.root.map(cell.below_iqr)
Q["global"] = Q.root.map(ga)
order = Q.groupby("cl").below.median().sort_values().index.tolist()
name = {c: f"L{i + 1}" for i, c in enumerate(order)}
Q["group"] = Q.cl.map(name)
print(f"\nk = {K} local groups, ordered by depth below the a-layer (L1 = lobula side):")
for c in order:
    q = Q[Q.cl == c]
    tops = M.loc[q.root].sum().sort_values(ascending=False)
    print(f"  {name[c]}: {len(q)} cells (T4 {int((q.type == 'T4').sum())}, T5 {int((q.type == 'T5').sum())}); depth below a "
          f"{q.below.quantile([.1, .25, .5, .75, .9]).round(1).tolist()} um; margin median {q.margin.median():.2f}; "
          f"global call {q['global'].value_counts().to_dict()}; top partners {', '.join(str(int(p)) for p in tops.index[:4])}")
tq = Q[Q.root.isin(targets)].sort_values(["type", "group"])
print(f"\nPR+3 targets with a local call: {len(tq)} of {len(targets)}")
print(tq[["root", "type", "group", "margin", "n_used", "below", "below_iqr", "dist_cols", "global"]].round(2).to_string(index=False))
print("\ntargets by type x group:")
print(pd.crosstab(tq.type, tq.group).to_string())
for lim in (2, 3, 5):
    q = Q[Q.dist_cols <= lim]
    print(f"\ncells within {lim} columns, by type x group ({len(q)} called):")
    print(pd.crosstab(q.type, q.group).to_string())
Q.to_csv(f"/Users/davidh/Data/Vibe/FAAB/tmp/{stamp}_t4t5_subtype_local_r{RADIUS:g}_k{K}.tsv", sep="\t", index=False)
cell.reset_index().rename(columns={"pre": "root"}).to_csv(f"/Users/davidh/Data/Vibe/FAAB/tmp/{stamp}_t4t5_depth_below_a.tsv", sep="\t", index=False)
