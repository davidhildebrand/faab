"""Clean Spelunker links for the cutouts to annotate first (David 2026-12-06: "clean links containing only those 4
boxes to start and a separate link for each one on its own"): one link with the chosen boxes, one per box. Each holds
only the EM, the box (thick border, its kind's color) and the R7s with synapses in it (from the refreshed list); no
predicted synapses, so annotators mark what they see (the predictions are compared afterwards). The view opens on the
box in 4 panels, zoomed so the 2 um box fills the 2D panels; in the combined link every box is its own layer, named
with its priority, so selecting a layer and clicking its box jumps there.
CAVE, read-only and light (David: "hitting CAVE very little"): one is_latest_roots call for the R7 ids (edited ones are
replaced by their latest roots), then one state upload per link, >= 2 s apart; a failed CAVE call stops the script.
--vendor (2026-12-06, for a paid annotation company; David: "consistent with previous cutouts"): the layout of the
earlier annotated cutouts (e.g. state 6106832455073792): 1 panel + 3D, EM, the segmentation hidden (here holding the
R7s, for reference), the box in a layer named 'box', and empty layers 'pre' (point tool: one point per presynaptic
site / T-bar) and 'ground truth' (line tool: one line from the T-bar to each postsynaptic partner); the combined link is
an overview with the boxes only.
Writes figures/cutouts/<stamp>_top<N>_<name>_ng.txt and prints the short links.
Usage: top_box_links.py REFRESHED.tsv [N=4] [--vendor]"""
import re
import sys

import numpy as np
import pandas as pd

from faab import nglink
from faab.clients.cave import client as cave_client, throttle
from faab.config import fig
from faab.partners.sheet import utc_stamp

BOX_COLOR = {"prediction check": "#F0E442", "R7 missed, cold": "#D55E00", "R7 missed, typical": "#FFFFFF",
             "R7 missed, under-predicted": "#E69F00"}
R7_COLORS = ["#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#E69F00"]  # Okabe-Ito, none of them the box's white/orange

VENDOR = "--vendor" in sys.argv
args = [a for a in sys.argv[1:] if a != "--vendor"]
reg, n = args[0], int(args[1]) if len(args) > 1 else 4
R = pd.read_csv(reg, sep="\t", dtype=str).fillna("")
R = R[R.priority.astype(float) <= n].sort_values("priority", key=lambda s: s.astype(float))
boxes = []
for x in R.itertuples():
    r7 = [m.group(1) for m in re.finditer(r"(\d{18}) \(([^)]*)\)", x.terminals) if "R7" in m.group(2)]
    boxes.append(dict(pri=int(float(x.priority)), box=x.box_id, kind=x.kind,
                      lo=[float(v) for v in x.lo_xyz.split(",")], hi=[float(v) for v in x.hi_xyz.split(",")],
                      center=[float(v) for v in x.center_xyz.split(",")], r7=r7))
ids = sorted({r for b in boxes for r in b["r7"]})
client, t = cave_client(), 0.0
t = throttle(t)
latest = dict(zip(ids, np.asarray(client.chunkedgraph.is_latest_roots([int(i) for i in ids])).astype(bool)))
now = {}
for i in ids:
    if latest[i]:
        now[i] = [i]
    else:
        t = throttle(t)
        now[i] = [str(int(v)) for v in client.chunkedgraph.get_latest_roots(int(i))]
        print(f"{i} was edited since the refresh: now {', '.join(now[i])}")
for b in boxes:
    b["r7"] = [v for r in b["r7"] for v in now[r]]


def vendor_spec(chosen, title):
    """the earlier annotated cutouts' layout: EM, segmentation hidden (the R7s), 'box', empty 'pre' and 'ground truth'
    (one box) or one box layer per box (the overview)"""
    s = spec(chosen, title)
    s["neurons"][0]["visible"] = False
    s["layout"] = "xy-3d"
    if len(chosen) == 1:
        b = chosen[0]
        s["annotations"] = [{"name": "box", "color": BOX_COLOR.get(b["kind"], "#F0E442"), "width": 4,
                             "boxes": [[b["lo"], b["hi"]]]},
                            {"name": "pre", "color": "#F0E442", "points": []},
                            {"name": "ground truth", "color": "#56B4E9", "lines": []}]
        s["select"] = "pre"
    return s


TOOLS = {"pre": "annotatePoint", "ground truth": "annotateLine"}


def state_of(s):
    st = nglink.clean_state(nglink.build(s))
    for L in st["layers"]:
        if L.get("name") in TOOLS:
            L["tool"] = TOOLS[L["name"]]
    return st


def spec(chosen, title):
    colors, k = {}, 0
    for b in chosen:
        for r in b["r7"]:
            if r not in colors:
                colors[r] = R7_COLORS[k % len(R7_COLORS)]
                k += 1
    names = [f"box {b['pri']}: {b['box']}" for b in chosen]
    return {"neurons": [{"name": "R7 in the box" + ("es" if len(chosen) > 1 else ""), "colors": colors, "ids": list(colors)}],
            "annotations": [{"name": nm, "color": BOX_COLOR.get(b["kind"], "#F0E442"), "width": 4,
                             "boxes": [[b["lo"], b["hi"]]]} for nm, b in zip(names, chosen)],
            "layout": "4panel", "position": chosen[0]["center"], "scale": 2500, "cross_scale": 0.5, "image": True,
            "select": names[0], "compact": True, "title": title}


stamp = utc_stamp()
mk, tag = (vendor_spec, "vendor_") if VENDOR else (spec, "")
links = [(f"top{n}_{tag}all", mk(boxes, f"top {n} cutouts"))] + [(f"top{n}_{tag}box{b['pri']}_{b['box']}", mk([b], b["box"]))
                                                                  for b in boxes]
for name, s in links:
    s.pop("title")
    st = state_of(s)
    url = nglink.to_url(st)
    path = fig(f"cutouts/{stamp}_{name}_ng.txt")
    open(path, "w").write(url + "\n")
    t = throttle(t)
    sid = client.state.upload_state_json(st)
    short = client.state.build_neuroglancer_url(sid, ngl_url="https://spelunker.cave-explorer.org")
    print(f"{name}: {short}")
