"""How far on the lobula plate side must a cell body be to mean 'T cell'? r = distance to the lobula plate / (distance
to the lamina + distance to the lobula plate): 0 = at the lobula plate, 1 = at the lamina. Fly: T2 / T2a / T3 against
Tm / Mi cells (cached positions). Aedes: the pool's T-side cells by arbor shape (nuclei at the search's checkpoint).
No network. Usage: soma_ratio_check.py"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
from faab import ol_meshes  # noqa: E402

d = run_dir("fly")
S = pd.read_csv(os.path.join(d, "soma_side_cells.tsv"), sep="\t").dropna(subset=["x"])
P = S[["x", "y", "z"]].to_numpy(float) * 0.008
la = cKDTree(np.load(os.path.join(d, "mesh_LA.npz"))["v"]).query(P)[0]
lop = cKDTree(np.load(os.path.join(d, "mesh_LOP.npz"))["v"]).query(P)[0]
S["r"] = lop / (la + lop)
S["grp"] = np.where(S.type.isin(["T2", "T2a", "T3"]), "T2 / T2a / T3", np.where(S.type.str.match(r"T[45]"), "T4 / T5", "Tm / Mi"))
qs = [0.01, 0.05, 0.5, 0.95, 0.99]
print("fly, r by group (quantiles 1 / 5 / 50 / 95 / 99%):")
for g, v in S.groupby("grp").r:
    print(f"  {g}: {len(v)} cells; " + ", ".join(f"{x:.2f}" for x in v.quantile(qs)))
T, M = S[S.grp == "T2 / T2a / T3"].r, S[S.grp == "Tm / Mi"].r
for thr in (0.5, 0.4, 0.35, 0.3, 0.25, 0.2):
    print(f"  r < {thr}: T2 / T2a / T3 kept {100 * (T < thr).mean():.1f}%, Tm / Mi let in {100 * (M < thr).mean():.2f}%")
# Aedes
A = pd.read_csv(os.path.join(run_dir("20261206"), "t2t3_search_v2.tsv"), sep="\t")
A = A[A.um_LA.notna()].copy()
A["r"] = A.um_LOP / (A.um_LA + A.um_LOP)
short = {"proximal only (T3-like)": "T3-like", "mostly proximal (T2a-like)": "T2a-like", "distal + proximal (T2- or Tm-like)": "T2-like", "other (Tm-like)": "other arbor"}
A["arbor"] = A.kind.map(short)
print("\nAedes pool cells with a nucleus, r by arbor shape (quantiles 5 / 25 / 50 / 75 / 95%) and how many fall under thresholds:")
for a, g in A.groupby("arbor"):
    print(f"  {a}: {len(g)} cells; r " + ", ".join(f"{x:.2f}" for x in g.r.quantile([.05, .25, .5, .75, .95]))
          + f"; r < 0.5: {int((g.r < 0.5).sum())}, r < 0.3: {int((g.r < 0.3).sum())}, r < 0.2: {int((g.r < 0.2).sum())}")
print("\nAedes T2-like and other-arbor cells with r < 0.5, sorted:")
q = A[A.arbor.isin(["T2-like", "other arbor"]) & (A.r < 0.5)].sort_values("r")
print(q[["root", "arbor", "r", "um_LA", "um_LOP", "n_in", "n_out", "in_mi1", "out_t45", "lo_out_depth"]].round(2).to_string(index=False))
