"""c-like vs d-like by dendrite direction, for the whole census (David 2026-12-29: "separate c-like from d-like with a
second landmark if one exists"). The second landmark is the local a - b axis: a-like and b-like cells are called by
depth below the first lobula plate layer everywhere (a < 1.5 um, b 1.5-6 um; well separated), and their dendrites point
in opposite directions. For every cell, its branch direction (newest *_t4t5ld_dendrites.tsv, 'bangle') is expressed
relative to the mean direction of the a-like cells of the same kind (T4 / T5) around it (b-like ones count turned by
180 degrees): rel = 0 for a, 180 for b. In the local patch (cells with a partner-group call) c-like sit near +72
degrees and d-like near -80, so a deep cell (> 6 um) is called c for rel > 0 and d for rel < 0, with |sin rel| as the
margin. Validated against the partner groups (which never used the dendrites). Writes tmp/<stamp>_t4t5_direction_calls.tsv.
No network. Usage: t4t5_direction_calls.py CALLS.tsv [RADIUS_UM=20] [MIN_REF=6] [MIN_NODES=3]"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from faab.partners.sheet import utc_stamp

OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
calls = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str}).drop_duplicates("root")
RADIUS = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
MIN_REF = int(sys.argv[3]) if len(sys.argv) > 3 else 6
MIN_NODES = int(sys.argv[4]) if len(sys.argv) > 4 else 3
D = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_dendrites.tsv")))[-1], sep="\t", dtype={"root": str})
D = D.merge(calls[["root", "local_group", "depth_class", "below", "dist_cols"]], on="root", how="left")
D["g"] = D.local_group.map({"L1": "a", "L2": "b", "L3": "c", "L4": "d"})
D["dir_ok"] = (D.blen > 0) & (D.n_den_nodes >= MIN_NODES)
wrap = lambda a: (np.asarray(a, float) + 180.0) % 360.0 - 180.0  # noqa: E731
print(f"census {len(D)}; with a branch direction {int(D.dir_ok.sum())}; depth class {D.depth_class.value_counts(dropna=False).to_dict()}")
D["rel"], D["n_ref"], D["ref_R"] = np.nan, 0, np.nan
for t in ("T4", "T5"):
    ref = D[(D.type == t) & D.dir_ok & D.depth_class.isin(["a", "b"])]
    ang = np.radians(np.where(ref.depth_class == "a", ref.bangle, ref.bangle + 180.0))
    tree = cKDTree(ref[["cen_x", "cen_y", "cen_z"]].to_numpy(float))
    q = D[(D.type == t) & D.dir_ok]
    P = q[["cen_x", "cen_y", "cen_z"]].to_numpy(float)
    for i, (idx, p) in enumerate(zip(q.index, P)):
        nb = tree.query_ball_point(p, RADIUS)
        nb = [j for j in nb if ref.index[j] != idx]  # never its own direction
        if len(nb) < MIN_REF:
            nb = [j for j in tree.query(p, k=min(MIN_REF + 1, len(ref)))[1] if ref.index[j] != idx][:MIN_REF]
        a = ang[nb]
        m = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
        D.at[idx, "rel"] = float(wrap(q.bangle.iloc[i] - np.degrees(m)))
        D.at[idx, "n_ref"] = len(nb)
        D.at[idx, "ref_R"] = float(np.hypot(np.sin(a).mean(), np.cos(a).mean()))
ok = D.rel.notna()
print(f"relative direction for {int(ok.sum())} cells; reference cells per cell median {D[ok].n_ref.median():.0f}; coherence of the local a - b axis "
      f"(resultant length of the reference directions) 10 / 50 / 90% = {D[ok].ref_R.quantile([.1, .5, .9]).round(2).tolist()}")


def circ(a):
    a = np.radians(np.asarray(a, float))
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))), float(np.hypot(np.sin(a).mean(), np.cos(a).mean()))


bins = np.arange(-180, 181, 30)
for t in ("T4", "T5"):
    q = D[ok & (D.type == t)]
    print(f"\n===== {t} =====")
    print("  relative direction by depth class (whole census): mean (R, n); histogram in 30-degree bins from -180")
    for dc in ("a", "b", "deep"):
        x = q[q.depth_class == dc]
        m, R = circ(x.rel)
        print(f"     {dc:4s}: {m:7.1f} deg (R {R:.2f}, n {len(x)}); {np.histogram(x.rel, bins)[0].tolist()}")
    print("  the same for the partner groups of the local patch:")
    for g in ("a", "b", "c", "d"):
        x = q[q.g == g]
        m, R = circ(x.rel)
        print(f"     {g}-like: {m:7.1f} deg (R {R:.2f}, n {len(x)}); {np.histogram(x.rel, bins)[0].tolist()}")
    v = q[q.g.isin(["c", "d"])]
    call = np.where(v.rel > 0, "c", "d")
    print(f"  validation, partner group vs direction (c if rel > 0, d if rel < 0): agree {np.mean(call == v.g):.0%} of {len(v)}; "
          f"with margin |sin rel| >= 0.5: {np.mean(call[np.abs(np.sin(np.radians(v.rel))) >= 0.5] == v.g[np.abs(np.sin(np.radians(v.rel))) >= 0.5]):.0%} "
          f"of {int((np.abs(np.sin(np.radians(v.rel))) >= 0.5).sum())}")
    w = q[q.g.isin(["a", "b"])]
    callab = np.where(np.cos(np.radians(w.rel)) > 0, "a", "b")
    print(f"  a vs b by direction against the partner groups (a if within 90 degrees of the local a direction): agree {np.mean(callab == w.g):.0%} of {len(w)}")
    # deep cells by distance from the axis: does the two-lobe split hold away from the patch?
    deep = q[q.depth_class == "deep"]
    for lo, hi in ((0, 8), (8, 16), (16, 30), (30, 200)):
        x = deep[(deep.dist_cols >= lo) & (deep.dist_cols < hi)]
        if len(x) >= 20:
            s_ = np.abs(np.sin(np.radians(x.rel)))
            print(f"     deep cells {lo}-{hi} columns from the PR group 1 axis: n {len(x)}; rel > 0 (c) {int((x.rel > 0).sum())}, rel < 0 (d) {int((x.rel < 0).sum())}; "
                  f"margin >= 0.5 in {np.mean(s_ >= 0.5):.0%}; histogram {np.histogram(x.rel, bins)[0].tolist()}")
# ---- the combined call
D["dir_call"] = ""
deep = ok & (D.depth_class == "deep")
D.loc[deep, "dir_call"] = np.where(D.loc[deep, "rel"] > 0, "c", "d")
D["margin"] = np.abs(np.sin(np.radians(D.rel)))
D["subtype"] = D.depth_class.map({"a": "a", "b": "b"})
D.loc[deep, "subtype"] = D.loc[deep, "dir_call"]
D.loc[(D.depth_class == "deep") & ~ok, "subtype"] = "c or d"
D["subtype_basis"] = np.where(D.depth_class.isin(["a", "b"]), "depth", np.where(deep, "depth + dendrite direction", np.where(D.depth_class == "deep", "depth only", "")))
print("\ncensus composition (a / b by depth; c / d by dendrite direction among the deep cells):")
print(pd.crosstab(D.type, D.subtype.fillna("no depth"), margins=True).to_string())
print("deep cells with a weak margin (|sin rel| < 0.5):", int((deep & (D.margin < 0.5)).sum()), "of", int(deep.sum()))
print("partner group vs the combined call, local patch:")
print(pd.crosstab(D[D.g.notna()].g, D[D.g.notna()].subtype.fillna("none")).to_string())
out = f"/Users/davidh/Data/Vibe/FAAB/tmp/{utc_stamp()}_t4t5_direction_calls.tsv"
D[["root", "type", "depth_class", "below", "g", "bangle", "rel", "margin", "n_ref", "ref_R", "n_den_nodes", "dir_call", "subtype", "subtype_basis", "dist_cols"]].to_csv(out, sep="\t", index=False)
print("written", out)
