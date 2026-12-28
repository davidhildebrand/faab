"""How many short T cells per column? A collaborator's expectation (via David, 2026-12-27): all three types may be
short (T3-like). The fly has one T2, one T2a and one T3 per column and four T4 per column, so three
short types would give 0.75 short T cells per T4 cell, one type 0.25. Here: the lobe's medulla sheet cut into tiles;
per tile the number of short T-wired cells (tmp/t_cells_layers.tsv) against the number of T4 cells (T4 / T5
candidates with >= 80 dendrite inputs in the medulla). Unproofread fragments push the count both ways (a cell in
two pieces counts twice; a cell under 60 inputs is not in the pool), so the tiles with the most complete cells
(largest short T cells) are shown apart. No network.
Usage: t_cells_per_column.py RUN SCAN.parquet"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import VOX  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import TMP  # noqa: E402

run, scan = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(TMP, "t_cells_layers.tsv"), sep="\t", dtype={"root": str})
G = pd.read_csv(os.path.join(TMP, "t_cells_split.tsv"), sep="\t", dtype={"root": str}).set_index("root")
R = pd.read_parquet(scan).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
me = list(ol_meshes.FINE).index("ME_R")
ME = FT.load_aedes(run)["faces"]["ME"]
snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
t45 = set(R.index[R.t4t5_R])
I4 = S[S.post_root.isin(t45) & (S.roi == me)]
n4 = I4.groupby("post_root").size()
keep = set(n4.index[n4 >= 80])
I4 = I4[I4.post_root.isin(keep)]
X = snap.static(I4.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[I4.id.to_numpy()].to_numpy(float) * VOX
p4 = pd.DataFrame(X, columns=["x", "y", "z"]).assign(cell=I4.post_root.to_numpy()).groupby("cell").median()
p4 = pd.DataFrame(ME.slide(p4.to_numpy(float), d_ref=0.7), index=p4.index, columns=["x", "y", "z"])
short = P[P.set == "T-wired, proximal inputs (T3-like)"].join(G[["x", "y", "z"]], on="root").dropna(subset=["x"])
ps = short[["x", "y", "z"]].to_numpy(float)
print(f"T4 cells (>= 80 dendrite inputs in the medulla) {len(p4):,}; short T cells with a position {len(ps)}; overall {len(ps) / len(p4):.2f} short T per T4 "
      f"= {4 * len(ps) / len(p4):.1f} per column if a column has four T4 cells")
allp = np.vstack([p4.to_numpy(), ps])
c = allp.mean(axis=0)
U = np.linalg.svd(allp - c, full_matrices=False)[2][:2]
a4, as_ = (p4.to_numpy() - c) @ U.T, (ps - c) @ U.T
for tile in (40.0, 25.0):
    k4 = np.floor(a4 / tile).astype(int)
    ks = np.floor(as_ / tile).astype(int)
    c4 = pd.Series(1, index=pd.MultiIndex.from_arrays(k4.T)).groupby(level=[0, 1]).sum()
    cs = pd.Series(1, index=pd.MultiIndex.from_arrays(ks.T)).groupby(level=[0, 1]).sum()
    big = pd.Series(short.n_in.to_numpy(), index=pd.MultiIndex.from_arrays(ks.T)).groupby(level=[0, 1]).median()
    T = pd.DataFrame({"t4": c4, "short": cs, "short_inputs": big}).fillna({"short": 0})
    T = T[T.t4 >= (30 if tile == 40 else 12)]
    T["per_column"] = 4 * T.short / T.t4
    q = T.per_column.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    print(f"\ntiles of {tile:.0f} um with enough T4 cells: {len(T)}; short T cells per column (4 x short / T4): "
          + ", ".join(f"{int(100 * k)}%: {v:.2f}" for k, v in q.items()))
    top = T.sort_values("per_column", ascending=False).head(8)
    print("  the fullest tiles (T4 cells, short T cells, per column, median inputs of the short T cells): "
          + "; ".join(f"{int(r.t4)}, {int(r.short)}, {r.per_column:.2f}, {r.short_inputs:.0f}" for r in top.itertuples()))
    h = np.histogram(T.per_column, bins=[0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 10])[0]
    print("  tiles by short T cells per column (0-0.25, -0.5, -0.75, -1, -1.25, -1.5, -2, -3, more): " + ", ".join(str(x) for x in h))
