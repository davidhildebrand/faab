"""Two Spelunker links, one for T4 and one for T5: the census cells within LIM columns of the home column, colored by
local group (L1..L4 = a-like..d-like, colorblind-safe), seen EDGE-ON to the lobula plate layers: the view direction
lies inside the first (lobula-side) layer at the home column, the layer normal runs up-down on the screen, so the four
groups' terminals stack as bands. Orthographic (no perspective), centred on the shown cells' lobula-plate terminals.

Normal: the direction of least spread of the group-1 (a-like) cells' lobula-plate output synapses within FIT columns,
signed toward the deepest group. In-layer view direction: the standard side view's direction (biweekly_update.side_view)
projected into the layer. The printed table (each group's terminal depth along the normal) is the check that the
picture's up-down axis is the layer axis. Two state uploads, read-only.
Usage: t4t5_subtype_typed_links.py LOCAL_CALLS.tsv [LIM=3] [SCALE=1500] [FIT=5] [REACHED.tsv]
  REACHED.tsv (optional, from prg1_to_census_subtypes.py): show only cells with a path from PR group 1."""
import glob
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/davidh/Data/Vibe/FAAB/faab/scripts/updates")
import biweekly_update as BU  # noqa: E402
from faab import nglink  # noqa: E402
from faab.clients.cave import client as cave_client  # noqa: E402

Q = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str})
lim = float(sys.argv[2]) if len(sys.argv) > 2 else 3
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1500
fit = float(sys.argv[4]) if len(sys.argv) > 4 else 5
reached = None
if len(sys.argv) > 5:
    A = pd.read_csv(sys.argv[5], sep="\t", dtype={"root": str})
    reached = set(A.root[A.reached.astype(str) == "True"])
out = pd.read_parquet(sorted(glob.glob("/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5/*_t4t5ld_out.parquet"))[-1])
lop = out[out.region == "LOP_R"].copy()
lop["pre"] = lop.pre_root.astype(str)
grp = dict(zip(Q.root, Q.group))

# ---- the layer normal at the home column
near = Q[Q.dist_cols <= fit]
a_pts = lop[lop.pre.isin(near[near.group == "L1"].root)][["x", "y", "z"]].to_numpy(float)
c0 = np.median(a_pts, 0)
w, v = np.linalg.eigh(np.cov((a_pts - c0).T))
n = v[:, 0]
d_pts = lop[lop.pre.isin(near[near.group == "L4"].root)][["x", "y", "z"]].to_numpy(float)
if (np.median(d_pts, 0) - c0) @ n < 0:
    n = -n
print(f"first-layer synapses used: {len(a_pts)}; spread along / across the layer (SD): {np.sqrt(w[0]):.1f} / "
      f"{np.sqrt(w[1]):.1f} / {np.sqrt(w[2]):.1f} um")
for g in ("L1", "L2", "L3", "L4"):
    p = (lop[lop.pre.isin(Q[(Q.dist_cols <= lim) & (Q.group == g)].root)][["x", "y", "z"]].to_numpy(float) - c0) @ n
    print(f"  {g}: terminals along the layer normal, 25 / 50 / 75%: {np.percentile(p, [25, 50, 75]).round(1).tolist()} um")

# ---- the view: into the screen along the layer, the normal up-down
q0 = np.array(BU.side_view()[0], float)  # [x, y, z, w]
x, y, z, w_ = q0
R0 = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w_), 2 * (x * z + y * w_)],
               [2 * (x * y + z * w_), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w_)],
               [2 * (x * z - y * w_), 2 * (y * z + x * w_), 1 - 2 * (x * x + y * y)]])
right0, down0, into0 = R0[:, 0], R0[:, 1], R0[:, 2]
down = n if n @ down0 >= 0 else -n
into = into0 - (into0 @ down) * down
if np.linalg.norm(into) < 0.3:  # the side view looks nearly along the normal: use its left-right axis instead
    into = right0 - (right0 @ down) * down
into /= np.linalg.norm(into)
right = np.cross(down, into)
R = np.array([right, down, into]).T
qw = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
if qw > 1e-6:
    quat = [(R[2, 1] - R[1, 2]) / (4 * qw), (R[0, 2] - R[2, 0]) / (4 * qw), (R[1, 0] - R[0, 1]) / (4 * qw), qw]
else:
    ax = np.linalg.eigh((R + R.T) / 2)[1][:, -1]
    quat = [ax[0], ax[1], ax[2], 0.0]
print(f"layer normal vs the side view's down / into / right: {np.degrees(np.arccos(abs(n @ down0))):.0f} / "
      f"{np.degrees(np.arccos(abs(n @ into0))):.0f} / {np.degrees(np.arccos(abs(n @ right0))):.0f} degrees; "
      f"the first (lobula-side) layer is at the {'TOP' if down @ n > 0 else 'BOTTOM'} of the picture; "
      f"view direction vs the side view: {np.degrees(np.arccos(np.clip(into @ into0, -1, 1))):.0f} degrees")

names = {"L1": "group 1, first layer (a-like)", "L2": "group 2, second layer (b-like)",
         "L3": "group 3, deep (c-like)", "L4": "group 4, deepest (d-like)"}
colors = {"L1": "#0072B2", "L2": "#E69F00", "L3": "#009E73", "L4": "#CC79A7"}
c = cave_client()
for t in ("T4", "T5"):
    q = Q[(Q.dist_cols <= lim) & (Q.type == t)]
    if reached is not None:
        q = q[q.root.isin(reached)]
    pts = lop[lop.pre.isin(q.root)][["x", "y", "z"]]
    center = (pts.median().to_numpy(float) * 1000 / np.array([16, 16, 45])).round(0).tolist()
    spec = {"meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"], "alpha": BU.PIC_MESH[0], "color": BU.PIC_MESH[2]}],
            "neuropil_alpha_scale": 1.0,
            "neurons": [{"name": f"{t} {names[g]}: {int((q.group == g).sum())} cells", "color": colors[g],
                         "ids": q[q.group == g].root.tolist()} for g in ("L1", "L2", "L3", "L4")],
            "layout": "3d", "view": [float(k) for k in quat], "position": center, "scale": scale}
    state = nglink.clean_state(nglink.build(spec))
    for L in state["layers"]:
        if L.get("name") == nglink.BASE_MESH["OL"]:
            L["meshSilhouetteRendering"] = BU.PIC_MESH[1]
    state["showAxisLines"] = False
    state["layout"] = {"type": "3d", "orthographicProjection": True}
    print(f"{t}: {len(q)} cells within {lim:g} columns{' with a path from PR group 1' if reached is not None else ''}: "
          f"{q.group.value_counts().sort_index().to_dict()}")
    print(c.state.build_neuroglancer_url(c.state.upload_state_json(state), ngl_url="https://spelunker.cave-explorer.org"))
    time.sleep(5)
