"""Do the short T cells fall into 'fed by Mi1-like cells' and 'not fed by them'? Fly: T2 takes 3.5% of its input
from Mi1, T2a 17%, T3 22% (tmp fly table), so a T2 counterpart would be a short T cell with next to no Mi1-like
input although a Mi1-like cell stands in its column. About a third of the Aedes columns have no Mi1-like cell
found yet, so each short T cell is first asked: is there a Mi1-like cell within NEAR um of it (positions slid to
one medulla depth)? Then the share of its input from Mi1-like cells, for cells with and without one nearby.
No network. Usage: t_cells_mi1_split.py RUN SCAN.parquet"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
import t2t3_search as TS  # noqa: E402
from common import VOX, run_dir  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import TMP  # noqa: E402

NEAR = 4.0
run, scan = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(TMP, "t_cells_layers.tsv"), sep="\t", dtype={"root": str})
G = pd.read_csv(os.path.join(TMP, "t_cells_split.tsv"), sep="\t", dtype={"root": str}).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
me = list(ol_meshes.FINE).index("ME_R")
K = pd.read_csv(os.path.join(run_dir(run), "clusters.tsv"), sep="\t")
K["new"] = K.cell.map(TS.carry(run, S))
mi1 = set(K.new[K.cluster.isin(["c01", "c09"]) & K.new.notna()].astype("int64"))
ME = FT.load_aedes(run)["faces"]["ME"]
snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
# Mi1-like cells: where their output sites in the proximal half of the medulla lie (that is where they meet the T cells)
O = S[S.pre_root.isin(mi1) & (S.roi == me)]
X = snap.static(O.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[O.id.to_numpy()].to_numpy(float) * VOX
d = ME.depth(X)[0]
pm = pd.DataFrame(X[d >= 0.6], columns=["x", "y", "z"]).assign(cell=O.pre_root.to_numpy()[d >= 0.6]).groupby("cell").median()
pm = ME.slide(pm.to_numpy(float), d_ref=0.7)
short = P[P.set == "T-wired, proximal inputs (T3-like)"].join(G[["x", "y", "z"]], on="root").dropna(subset=["x"]).copy()
dist = cKDTree(pm).query(short[["x", "y", "z"]].to_numpy(float))[0]
short["mi1_um"] = dist
print(f"Mi1-like cells with proximal medulla outputs {len(pm)}; short T cells {len(short)}; a Mi1-like cell within {NEAR:.0f} um: {int((dist <= NEAR).sum())}; "
      f"distance to the nearest (10 / 50 / 90%): {np.percentile(dist, 10):.1f} / {np.percentile(dist, 50):.1f} / {np.percentile(dist, 90):.1f} um")
bins = [0, 0.01, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 1.0]
for name, g in (("with a Mi1-like cell nearby", short[short.mi1_um <= NEAR]), ("none nearby", short[short.mi1_um > NEAR])):
    h = np.histogram(g.in_from_Mi1, bins=bins)[0]
    print(f"\n{name}: {len(g)} cells; share of input from Mi1-like cells, median {g.in_from_Mi1.median():.3f}")
    print("  cells per share bin (0-1%, 1-3, 3-6, 6-10, 10-15, 15-20, 20-30, more): " + ", ".join(str(x) for x in h))
near = short[short.mi1_um <= NEAR]
lowm = near[near.in_from_Mi1 < 0.03]
high = near[near.in_from_Mi1 >= 0.06]
cols = ["n_in", "n_out", "lo_out_layers", "me_in_layers", "out_to_VPN", "in_from_t45in_run", "c02", "c07", "c10", "t_side_score"]
print(f"\nwith a Mi1-like cell nearby: next to no Mi1-like input (< 3%) {len(lowm)} cells, clearly fed (>= 6%) {len(high)} cells; medians:")
print(pd.DataFrame({"< 3%": lowm[cols].median(), ">= 6%": high[cols].median()}).round(3).T.to_string())
print("  soma: < 3% " + str(lowm.soma.value_counts().to_dict()) + "; >= 6% " + str(high.soma.value_counts().to_dict()))
short.to_csv(os.path.join(TMP, "t_cells_mi1_split.tsv"), sep="\t", index=False)
