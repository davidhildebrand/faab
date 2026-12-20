"""Review links for older point-labeled cutouts: hand presynaptic sites vs synapses_v2 predictions in one box.

Layers (Okabe-Ito, plain names): the box (white); hand-labeled presynaptic sites a prediction found (blue) or missed
(orange); predictions with no hand-labeled site nearby (reddish purple, pre -> post lines); predictions matching a hand
site (yellow lines); v1 ('synapses') predicted presynaptic points (sky blue, hidden). 'Nearby' = within R nm
(default 250, as in tbar_compare.py). Network-free except for the v1 cache tbar_compare.py fills.

Usage: tbar_review_links.py OLD_STATES_DIR STATE_ID [STATE_ID ...] [--r=250]
Writes figures/cutouts/<stamp>_tbar_review_<state>_ng.txt (+ _spec.json); shorten with scripts/tools/ng_short_link.py.
"""
import datetime
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tbar_compare import NM, PAD, boxes_from_states, v1_for  # noqa: E402

from faab import nglink  # noqa: E402
from faab.config import fig  # noqa: E402


def v2_full(boxes, G=100):
    """synapses_v2 pre and post positions (voxels) in each padded box, from the local snapshot"""
    import pandas as pd
    import pyarrow.parquet as pq
    from faab.synsnap import ROOT
    cells = set()
    for b in boxes.values():
        a, z = ((b["lo"] - PAD) // G).astype(int), ((b["hi"] + PAD) // G).astype(int)
        for x in range(a[0], z[0] + 1):
            for y in range(a[1], z[1] + 1):
                for w in range(a[2], z[2] + 1):
                    cells.add((x << 42) | (y << 21) | w)
    cells = np.array(sorted(cells), np.int64)
    pf = pq.ParquetFile(os.path.join(ROOT, "static.parquet"))
    cols = ["pre_x", "pre_y", "pre_z", "post_x", "post_y", "post_z"]
    parts = []
    for g in range(pf.metadata.num_row_groups):
        tb = pf.read_row_group(g, columns=cols).to_pandas()
        x, y, z = (tb[c].to_numpy().astype(np.int64) for c in cols[:3])
        parts.append(tb[np.isin(((x // G) << 42) | ((y // G) << 21) | (z // G), cells)])
    T = pd.concat(parts, ignore_index=True)
    out = {}
    for k, b in boxes.items():
        P = T[["pre_x", "pre_y", "pre_z"]].to_numpy(float)
        m = np.all((P >= b["lo"] - PAD) & (P <= b["hi"] + PAD), axis=1)
        out[k] = (P[m], T.loc[m, ["post_x", "post_y", "post_z"]].to_numpy(float))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    R = float(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--r=")), 250))
    old_dir, want = args[0], set(args[1:])
    allb = boxes_from_states(old_dir, vendor=False)
    boxes = {k: b for k, b in allb.items() if want & set(b["states"])}
    v1 = v1_for(boxes)
    v2 = v2_full(boxes)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dd%H%M%StUTC")
    for k, b in boxes.items():
        sid = sorted(want & set(b["states"]))[0]
        lab = b["labels"]
        pre, post = v2[k]
        inside = np.all((pre >= b["lo"]) & (pre <= b["hi"]), axis=1)
        dl = cKDTree(pre * NM).query(lab * NM)[0] if len(pre) else np.full(len(lab), np.inf)
        dp = cKDTree(lab * NM).query(pre * NM)[0] if len(lab) else np.full(len(pre), np.inf)
        found, missed = lab[dl <= R], lab[dl > R]
        ok, lone = inside & (dp <= R), inside & (dp > R)
        v1pts = v1[k] / NM
        v1pts = v1pts[np.all((v1pts >= b["lo"]) & (v1pts <= b["hi"]), axis=1)]
        ctr = ((b["lo"] + b["hi"]) / 2).tolist()
        spec = {"layout": "xy-3d", "position": ctr, "image": True, "cross_scale": 0.5, "scale": 1500, "compact": True,
                "neurons": [],
                "annotations": [
                    {"name": "box", "color": "#FFFFFF", "boxes": [[b["lo"].tolist(), b["hi"].tolist()]], "width": 4},
                    {"name": "hand-labeled presynaptic sites the prediction found", "color": "#0072B2",
                     "points": found.tolist()},
                    {"name": "hand-labeled presynaptic sites the prediction missed", "color": "#E69F00",
                     "points": missed.tolist()},
                    {"name": "predictions with no hand-labeled site nearby", "color": "#CC79A7", "width": 3,
                     "lines": [[a.tolist(), c.tolist()] for a, c in zip(pre[lone], post[lone])]},
                    {"name": "predictions matching a hand-labeled site", "color": "#F0E442", "width": 2,
                     "lines": [[a.tolist(), c.tolist()] for a, c in zip(pre[ok], post[ok])]},
                    {"name": "older prediction table (v1), presynaptic points", "color": "#56B4E9", "visible": False,
                     "points": v1pts.tolist()},
                ]}
        base = fig(f"cutouts/{stamp}_tbar_review_{sid}")
        json.dump(spec, open(base + "_spec.json", "w"))
        open(base + "_ng.txt", "w").write(nglink.to_url(nglink.build(spec)) + "\n")
        print(f"{sid}: hand sites {len(lab)} (found {len(found)}, missed {len(missed)}); predictions in box "
              f"{int(inside.sum())} (matching {int(ok.sum())}, no hand site within {R:g} nm {int(lone.sum())}); "
              f"v1 in box {len(v1pts)} -> {base}_ng.txt")


if __name__ == "__main__":
    main()
