"""Fly control of the simple cell-body rule: is the cell body nearer to the lamina mesh or to the lobula plate mesh?
From the cached cell body positions of fly_soma_side.py and the fly run's meshes (no network).
Usage: fly_soma_side2.py"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402

d = run_dir("fly")
S = pd.read_csv(os.path.join(d, "soma_side_cells.tsv"), sep="\t").dropna(subset=["x"])
P = S[["x", "y", "z"]].to_numpy(float) * 0.008
for k in ("LA", "ME", "LO", "LOP"):
    S[f"um_to_{k}"] = cKDTree(np.load(os.path.join(d, f"mesh_{k}.npz"))["v"]).query(P)[0]
S["lop_side"] = S.um_to_LOP < S.um_to_LA
for t, g in S.groupby("type", sort=False):
    print(f"  {t}: {len(g)} cell bodies; nearer the lobula plate {100 * g.lop_side.mean():.0f}%; median distance to the lamina "
          f"{g.um_to_LA.median():.0f} um, to the lobula plate {g.um_to_LOP.median():.0f} um")
T = S[S.type.isin(["T2", "T2a", "T3"])]
M = S[S.type.str.startswith(("Tm", "Mi"))]
print(f"T2 / T2a / T3 nearer the lobula plate: {int(T.lop_side.sum())} of {len(T)}; Tm / Mi nearer the lamina: {int((~M.lop_side).sum())} of {len(M)}")
