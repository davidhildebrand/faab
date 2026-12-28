"""A collaborator's criterion for T2 / T2a / T3 (via David, 2026-12-27): without named layers, the arbors should lie
in the layers adjacent to the T4 / T5 dendrites, in the medulla and in the lobula, one layer deeper.
Layers measured against the T4 / T5 dendrites themselves (no absolute depth frame): a LayerFrame fitted to the T4
dendrite inputs in the medulla and one to the T5 dendrite inputs in the lobula (local planes; signed distance toward
the inside of the neuropil, in units of that dendrite layer's own thickness). Per pool cell: where its medulla INPUT
sites and its lobula OUTPUT sites lie against those two layers. Then: do the sets differ (T-wired short cells, the
middle-layer group, Tm-side cells), and do the short T cells fall into two lobula depths (fly: T2 ends one layer under
T5 in Lo2, T2a and T3 two layers under in Lo3)? Neighboring cells are compared, so a regional bias cancels.
No network. Usage: t_cells_layers.py RUN SCAN.parquet -> tmp/t_cells_layers.tsv"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import VOX  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

pd.set_option("display.width", 250)
run, scan = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(TMP, "t_cells_partners.tsv"), sep="\t", dtype={"root": str})
G = pd.read_csv(os.path.join(TMP, "t_cells_split.tsv"), sep="\t", dtype={"root": str}).set_index("root")
R = pd.read_parquet(scan).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
LABS = list(ol_meshes.FINE)
me, lo = LABS.index("ME_R"), LABS.index("LO_R")
t45 = set(R.index[R.t4t5_R])
snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)


def xyz(T):
    return snap.static(T.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[T.id.to_numpy()].to_numpy(float) * VOX


ref4 = xyz(S[S.post_root.isin(t45) & (S.roi == me)])
ref5 = xyz(S[S.post_root.isin(t45) & (S.roi == lo)])
F4 = FT.LayerFrame(ref4, ol_meshes.mesh("ME_R")[0] / 1000.0)
F5 = FT.LayerFrame(ref5, ol_meshes.mesh("LO_R")[0] / 1000.0)
print(f"T4 dendrite layer (medulla): {len(ref4):,} input sites, thickness {F4.scale:.1f} um; T5 dendrite layer (lobula): {len(ref5):,} input sites, thickness {F5.scale:.1f} um")
ids = set(P.root.astype("int64"))
Im = S[S.post_root.isin(ids) & (S.roi == me)]
Ol = S[S.pre_root.isin(ids) & (S.roi == lo)]
Il = S[S.post_root.isin(ids) & (S.roi == lo)]
dm = pd.DataFrame({"cell": Im.post_root.to_numpy(), "d": F4.signed(xyz(Im)) / F4.scale})
dl = pd.DataFrame({"cell": Ol.pre_root.to_numpy(), "d": F5.signed(xyz(Ol)) / F5.scale})
dli = pd.DataFrame({"cell": Il.post_root.to_numpy(), "d": F5.signed(xyz(Il)) / F5.scale})
A = pd.DataFrame(index=sorted(ids))
for name, D in (("me_in", dm), ("lo_out", dl), ("lo_in", dli)):
    g = D.groupby("cell").d
    A[f"{name}_layers"] = g.median()
    A[f"{name}_p10"], A[f"{name}_p90"] = g.quantile(0.1), g.quantile(0.9)
    A[f"{name}_width"] = A[f"{name}_p90"] - A[f"{name}_p10"]
A.index = A.index.astype(str)
P = P.join(A, on="root")
print("\nwhere the arbors lie, in units of the T4 / T5 dendrite layer's thickness (0 = in the layer, + = toward the inside of the neuropil); medians by set:")
g = P.groupby("set")
print(g[["me_in_layers", "me_in_width", "lo_out_layers", "lo_out_width", "lo_in_layers"]].median().round(2).assign(cells=g.size()).to_string())
from scipy.stats import mannwhitneyu  # noqa: E402
tw, tm = P[P.set == "T-wired, proximal inputs (T3-like)"], P[P.set == "Tm-side soma"]
for k in ("me_in_layers", "lo_out_layers", "me_in_width", "lo_out_width"):
    a, b = tw[k].dropna().to_numpy(), tm[k].dropna().to_numpy()
    print(f"  {k}: short T cells against Tm-side cells, AUC {mannwhitneyu(a, b).statistic / (len(a) * len(b)):.3f}")
# 'adjacent to T4 / T5 in both neuropils': within 0.3 .. 2.5 layers of the T4 layer in the medulla and of the T5 layer in the lobula, both arbors narrow
adj = P.me_in_layers.between(0.3, 2.5) & P.lo_out_layers.between(0.3, 2.5) & (P.me_in_width <= 2.5) & (P.lo_out_width <= 2.5)
P["adjacent"] = adj
print("\ncells with both arbors next to the T4 / T5 dendrite layers (0.3 to 2.5 layers inside, each arbor at most 2.5 layers wide), by set and soma:")
print(pd.crosstab(P.set, P.adjacent).to_string())
print(pd.crosstab(P.soma, P.adjacent).to_string())


def hist(v, lo_, hi_, n):
    h, e = np.histogram(v[~np.isnan(v)], bins=np.linspace(lo_, hi_, n + 1))
    return "  ".join(f"{e[i]:.1f}:{h[i]}" for i in range(n))


print("\nshort T cells (535): lobula output position under the T5 layer, in layers (bin start: cells)")
print("  " + hist(tw.lo_out_layers.to_numpy(float), -0.5, 4.0, 18))
print("short T cells: medulla input position against the T4 layer, in layers")
print("  " + hist(tw.me_in_layers.to_numpy(float), -0.5, 4.0, 18))
print("middle-layer group (107): lobula outputs / medulla inputs")
mid = P[P.set == "T-wired, middle-layer inputs"]
print("  " + hist(mid.lo_out_layers.to_numpy(float), -0.5, 4.0, 18))
print("  " + hist(mid.me_in_layers.to_numpy(float), -0.5, 8.0, 17))
# neighbors: does a cell's lobula depth differ from its nearest short-T neighbors' by about one layer (two types), or by noise (one)?
tw = tw.join(G[["x", "y", "z"]], on="root").dropna(subset=["x", "lo_out_layers", "me_in_layers"])
Q = tw[["x", "y", "z"]].to_numpy(float)
dist, j = cKDTree(Q).query(Q, k=7)
for k in ("lo_out_layers", "me_in_layers"):
    v = tw[k].to_numpy(float)
    dn = v[:, None] - v[j[:, 1:]]                      # against the 6 nearest short T cells
    far = v[:, None] - v[np.random.default_rng(0).integers(0, len(v), (len(v), 6))]  # against random short T cells
    print(f"\n{k}: difference between neighboring short T cells, median |difference| {np.median(np.abs(dn)):.2f} layers "
          f"(random pairs {np.median(np.abs(far)):.2f}); spread of one cell's value around its 6 neighbors' median: "
          f"sd {np.std(v - np.median(v[j[:, 1:]], axis=1)):.2f} layers")
    print("  histogram of neighbor differences (layers): " + hist(dn.ravel(), -2.5, 2.5, 20))
P.to_csv(os.path.join(TMP, "t_cells_layers.tsv"), sep="\t", index=False)
print("written tmp/t_cells_layers.tsv")
