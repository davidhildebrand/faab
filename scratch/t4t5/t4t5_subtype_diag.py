"""Why do the Aedes output-partner clusters look regional? (1) the big partners: how many census cells feed each,
the DEPTH of the synapses they receive (synapse level, normalized 0 = far face, 1 = lobula side), and the share of the
T4/T5 terminal field their inputs cover; (2) a map of the lobula plate (two in-sheet PCA axes, 6 x 6 bins): cells per
cluster and where the home column sits; (3) depth of the cells near the home column. No network.
Usage: t4t5_subtype_diag.py CALLS.tsv"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/davidh/Data/Vibe/FAAB/faab/scratch/t4t5")
import t4t5_layers_dendrites as TL  # noqa: E402

OUT = TL.OUT
newest = lambda tag: sorted(glob.glob(os.path.join(OUT, f"*_t4t5ld_{tag}")))[-1]  # noqa: E731
G = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str})
out = pd.read_parquet(newest("out.parquet"))
lop = out[out.region == "LOP_R"].copy()
pl = np.load(newest("lop_planes.npz"))
P = lop[["x", "y", "z"]].to_numpy(float)
d, j = TL.signed_depth(P, pl["C"], pl["N"])
lop["d"], lop["plane"] = d, j
r = lop.groupby("plane").d.quantile([0.05, 0.95]).unstack()
lop["dn"] = (lop.d - lop.plane.map(r[0.05])) / (lop.plane.map(r[0.95]) - lop.plane.map(r[0.05]))
# in-sheet map: PCA of all LOP outputs, first two axes
c0 = P.mean(0)
w, v = np.linalg.eigh(np.cov((P[::20] - c0).T))
ax = v[:, [2, 1]]
uv = (P - c0) @ ax
lop["u"], lop["v"] = uv[:, 0], uv[:, 1]
print(f"lobula plate T4/T5 terminal field: u {uv[:, 0].min():.0f}..{uv[:, 0].max():.0f} um, v {uv[:, 1].min():.0f}..{uv[:, 1].max():.0f} um; "
      f"PCA sd {np.sqrt(w[::-1]).round(1).tolist()} um")
cell = lop.groupby("pre_root").agg(u=("u", "median"), v=("v", "median"), dn=("dn", "median"))
cell.index = cell.index.astype(str)
G = G.join(cell, on="root")
sub = dict(zip(G.root, G.subtype))
# occupied 10 um bins of the field
bins = set(zip((uv[::5, 0] // 10).astype(int), (uv[::5, 1] // 10).astype(int)))
fan = lop.groupby("post_root").pre_root.nunique().sort_values(ascending=False)
print(f"\nbiggest partners (census cells feeding them; synapse depth median [10-90%]; share of the field's 10 um bins "
      f"their inputs touch; inputs by cluster):")
for p in fan.index[:36]:
    q = lop[lop.post_root == p]
    b = set(zip((q.u // 10).astype(int), (q.v // 10).astype(int)))
    cl = q.pre_root.astype(str).map(sub).value_counts(normalize=True).reindex(list("abcd")).fillna(0)
    print(f"  {int(p)}: {int(fan[p]):4d} cells, {len(q):5d} syn; depth {q.dn.median():.2f} [{q.dn.quantile(.1):.2f}-{q.dn.quantile(.9):.2f}]; "
          f"field {len(b & bins) / len(bins):.0%}, centre u {q.u.median():4.0f} v {q.v.median():4.0f}; "
          + " ".join(f"{k} {x:.0%}" for k, x in cl.items()))
# map of clusters
ue = np.quantile(G.u.dropna(), np.linspace(0, 1, 7))
ve = np.quantile(G.v.dropna(), np.linspace(0, 1, 7))
G["ub"] = np.clip(np.searchsorted(ue, G.u) - 1, 0, 5)
G["vb"] = np.clip(np.searchsorted(ve, G.v) - 1, 0, 5)
print("\nmap of the plate (6 x 6 bins of equal cell count per axis): cells per cluster a/b/c/d in each bin; * = bin of the home column")
home = G[G.dist_cols <= 2]
hb = (int(home.ub.median()), int(home.vb.median())) if len(home) else None
for vb in range(5, -1, -1):
    row = []
    for ub in range(6):
        q = G[(G.ub == ub) & (G.vb == vb)]
        c = q.subtype.value_counts().reindex(list("abcd")).fillna(0).astype(int)
        row.append(("*" if hb == (ub, vb) else " ") + "/".join(f"{x:3d}" for x in c))
    print("  " + " | ".join(row))
print(f"home column cells (<= 2 columns): u {home.u.median():.0f}, v {home.v.median():.0f} um; plate u range "
      f"{G.u.min():.0f}..{G.u.max():.0f}, v {G.v.min():.0f}..{G.v.max():.0f}")
# depth near the home column vs everywhere
for lim in (3, 5):
    q = G[G.dist_cols <= lim]
    print(f"cells within {lim} columns: depth quartiles {q.dn.quantile([.1, .25, .5, .75, .9]).round(2).tolist()} "
          f"(all cells {G.dn.quantile([.1, .25, .5, .75, .9]).round(2).tolist()})")
