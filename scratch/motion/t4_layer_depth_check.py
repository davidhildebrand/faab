"""Which side of the T4 dendrite layer do the short T cells' medulla inputs lie on? Depth along the medulla columns
(0 = distal face, 1 = proximal face; the column frame of the motion run) of: the T4 dendrite input sites, the short
T cells' medulla input sites, the middle-layer group's. And per region (the lobe cut into 4 x 4 tiles): is the answer
the same everywhere? No network. Usage: t4_layer_depth_check.py RUN SCAN.parquet"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import VOX  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

run, scan = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(TMP, "t_cells_layers.tsv"), sep="\t", dtype={"root": str})
R = pd.read_parquet(scan).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
me = list(ol_meshes.FINE).index("ME_R")
ME = FT.load_aedes(run)["faces"]["ME"]
thick = float(np.median(ME.T1 - ME.T0))
snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)


def sites(T):
    X = snap.static(T.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[T.id.to_numpy()].to_numpy(float) * VOX
    return X, ME.depth(X)[0]


t45 = set(R.index[R.t4t5_R])
X4, d4 = sites(S[S.post_root.isin(t45) & (S.roi == me)])
out = {"T4 dendrite inputs": (X4, d4)}
for name in ("T-wired, proximal inputs (T3-like)", "T-wired, middle-layer inputs", "Tm-side soma"):
    ids = set(P[P.set == name].root.astype("int64"))
    out[name] = sites(S[S.post_root.isin(ids) & (S.roi == me)])
print(f"medulla thickness along the columns {thick:.0f} um; depth of the sites (10 / 50 / 90%), and distance of the median from the T4 dendrite median:")
m4 = np.median(d4)
for k, (X, dd) in out.items():
    q = np.percentile(dd, [10, 50, 90])
    print(f"  {k}: {len(dd):,} sites; depth {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}; {(q[1] - m4) * thick:+.1f} um from the T4 dendrite layer (+ = more proximal)")
# per region
Xs, ds = out["T-wired, proximal inputs (T3-like)"]
allX = np.vstack([X4, Xs])
c = allX.mean(axis=0)
U = np.linalg.svd(allX - c, full_matrices=False)[2][:2]
a4, as_ = (X4 - c) @ U.T, (Xs - c) @ U.T
ex = [np.percentile(a4[:, i], [1, 99]) for i in (0, 1)]
b4 = [np.clip(((a4[:, i] - ex[i][0]) / (ex[i][1] - ex[i][0]) * 4).astype(int), 0, 3) for i in (0, 1)]
bs = [np.clip(((as_[:, i] - ex[i][0]) / (ex[i][1] - ex[i][0]) * 4).astype(int), 0, 3) for i in (0, 1)]
print("\nshort T inputs minus T4 dendrite inputs, um along the columns, per tile of the lobe (+ = short T more proximal; blank = too few sites):")
for i in range(4):
    row = []
    for j in range(4):
        m1, m2 = (b4[0] == i) & (b4[1] == j), (bs[0] == i) & (bs[1] == j)
        row.append(f"{(np.median(ds[m2]) - np.median(d4[m1])) * thick:+6.1f}" if m1.sum() >= 200 and m2.sum() >= 200 else "      ")
    print("   " + "  ".join(row))
