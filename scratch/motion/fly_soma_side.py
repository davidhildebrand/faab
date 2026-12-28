"""Fly control for the T2 / T3 search (neuPrint optic-lobe:v1.1, serial queries, cached): on which side of the medulla
do the cell bodies of T2 / T2a / T3 lie, against Tm / Mi / T4 / T5 cells, and does a cell's cable leave the medulla on
the distal side? Depth along the medulla columns from the fly frame (0 = distal face M1, 1 = proximal face M10).
Usage: fly_soma_side.py [N_SKELETONS_PER_TYPE]"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402

OUT = run_dir("fly")
TYPES = ["T2", "T2a", "T3", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "Tm20", "TmY5a", "Mi1", "Mi4", "Mi9", "T4a", "T5a"]
NSK = int(sys.argv[1]) if len(sys.argv) > 1 else 12
UM = 0.008


def nc():
    from faab.clients.neuprint import OPTIC_LOBE, client
    return client(OPTIC_LOBE)


c = None
p = os.path.join(OUT, "soma_side_cells.tsv")
if os.path.exists(p):
    S = pd.read_csv(p, sep="\t")
else:
    c = nc()
    S = c.fetch_custom("MATCH (n:Neuron) WHERE n.type IN " + str(TYPES) + " RETURN n.bodyId AS id, n.type AS type, "
                       "n.somaLocation.x AS x, n.somaLocation.y AS y, n.somaLocation.z AS z, n.pre AS pre, n.post AS post")
    S.to_csv(p, sep="\t", index=False)
ME = FT.fly_faces()["ME"]
has = S.x.notna()
S.loc[has, "soma_depth"] = ME.depth(S.loc[has, ["x", "y", "z"]].to_numpy(float) * UM)[0]
print("cell body depth along the medulla columns (0 = distal face, 1 = proximal face):")
for t in TYPES:
    g = S[S.type == t]
    v = g.soma_depth.dropna()
    if not len(v):
        print(f"  {t}: {len(g)} cells, none with a cell body position")
        continue
    print(f"  {t}: {len(g)} cells, {len(v)} with a cell body; median depth {v.median():.2f} (10-90%: {v.quantile(.1):.2f} to "
          f"{v.quantile(.9):.2f}); distal side (< 0.3) {100 * (v < 0.3).mean():.0f}%, proximal side (> 0.7) {100 * (v > 0.7).mean():.0f}%")
# cable: skeleton node depths of a few cells per type
p2 = os.path.join(OUT, "soma_side_cable.tsv")
done = pd.read_csv(p2, sep="\t") if os.path.exists(p2) else pd.DataFrame(columns=["id", "type"])
rows = done.to_dict("records")
rng = np.random.default_rng(0)
for t in ["T2", "T2a", "T3", "Tm1", "Tm2", "Tm4", "Tm9", "Mi1"]:
    ids = S[S.type == t].id.to_numpy()
    pick = [int(i) for i in rng.choice(ids, min(NSK, len(ids)), replace=False)]
    for i in pick:
        if (done.id == i).any():
            continue
        c = c or nc()
        time.sleep(0.5)
        try:
            sk = c.fetch_skeleton(i, heal=False, format="pandas")
        except Exception as e:
            print(f"   no skeleton for {t} {i}: {str(e)[:80]}")
            continue
        d = ME.depth(sk[["x", "y", "z"]].to_numpy(float) * UM)[0]
        rows.append(dict(id=i, type=t, nodes=len(d), cable_min=float(d.min()), cable_d02=float(np.percentile(d, 2)),
                         cable_d98=float(np.percentile(d, 98)), frac_distal=float((d < 0.35).mean()), n_outside=int((d < -0.05).sum())))
    pd.DataFrame(rows).to_csv(p2, sep="\t", index=False)
C = pd.DataFrame(rows)
print("\ncable (skeleton nodes) of sampled cells: how far distal does it reach?")
for t, g in C.groupby("type", sort=False):
    print(f"  {t}: {len(g)} cells; most distal cable depth median {g.cable_min.median():.2f} (range {g.cable_min.min():.2f} to "
          f"{g.cable_min.max():.2f}); leaves the medulla distally (< -0.05) {int((g.cable_min < -0.05).sum())} of {len(g)}; "
          f"share of cable in the distal third {100 * g.frac_distal.median():.0f}%")
