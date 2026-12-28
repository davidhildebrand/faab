"""One Spelunker link: the census T4/T5 within LIM columns of the home column, colored by local group (L1..L4 =
a-like..d-like, colorblind-safe), side view centred on their lobula-plate terminals. One state upload, read-only.
Usage: t4t5_subtype_home_link.py LOCAL_CALLS.tsv [LIM]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/davidh/Data/Vibe/FAAB/faab/scripts/updates")
import biweekly_update as BU  # noqa: E402
from faab import nglink  # noqa: E402
from faab.clients.cave import client as cave_client  # noqa: E402

Q = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str})
lim = float(sys.argv[2]) if len(sys.argv) > 2 else 3
Q = Q[Q.dist_cols <= lim]
out = pd.read_parquet(sorted(glob.glob("/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5/*_t4t5ld_out.parquet"))[-1])
lop = out[(out.region == "LOP_R") & out.pre_root.astype(str).isin(Q.root)]
center = (lop[["x", "y", "z"]].median().to_numpy(float) * 1000 / np.array([16, 16, 45])).round(0).tolist()
names = {"L1": "group 1, lobula-side layer (a-like)", "L2": "group 2, second layer (b-like)",
         "L3": "group 3, deep (c-like)", "L4": "group 4, deepest (d-like)"}
colors = {"L1": "#0072B2", "L2": "#E69F00", "L3": "#009E73", "L4": "#CC79A7"}
side = BU.side_view()
spec = {"meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"], "alpha": BU.PIC_MESH[0], "color": BU.PIC_MESH[2]}],
        "neuropil_alpha_scale": 1.0,
        "neurons": [{"name": f"{names[g]}: {int((Q.group == g).sum())} cells", "color": colors[g],
                     "ids": Q[Q.group == g].root.tolist()} for g in ("L1", "L2", "L3", "L4")],
        "layout": "3d", "view": side[0], "position": center, "scale": 3500}
state = nglink.clean_state(nglink.build(spec))
for L in state["layers"]:
    if L.get("name") == nglink.BASE_MESH["OL"]:
        L["meshSilhouetteRendering"] = BU.PIC_MESH[1]
state["showAxisLines"] = False
c = cave_client()
print(f"{len(Q)} cells within {lim:g} columns: {Q.group.value_counts().sort_index().to_dict()}")
print(c.state.build_neuroglancer_url(c.state.upload_state_json(state), ngl_url="https://spelunker.cave-explorer.org"))
