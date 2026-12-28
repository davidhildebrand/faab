"""T2 / T3 candidates: T cell, Tm cell, or open? (the 2026-12-27 rebuild of the T2T3s tab)
 1 cell body   the nucleus on the cell's current root (one CAVE live query, read-only): nearer the lobula plate mesh =
               T side, nearer the lamina mesh = Tm side (fly: T2 / T2a / T3 nearer the lobula plate 2,728 of 2,728)
 2 cable       L2 skeleton (saved by t2t3_tab.py points): cable that leaves the medulla on the distal side, or a bare
               fiber >= 15 um distal of the cell's synapses = the fiber a Tm cell sends to its cell body
 3 wiring      only where 1 and 2 say nothing: share of outputs in the lobula and share of input from Mi1-like cells,
               thresholds learned on the cells that 1 and 2 decide. Tm only when BOTH are Tm-like; one each = open.
Usage: t2t3_call.py STATUS.tsv -> STATUS with soma (now), call, call_why, cable_min, bare_um as *_call.tsv"""
import datetime
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from faab import ol_meshes  # noqa: E402
from faab.clients.cave import client as cave_client  # noqa: E402
from faab.config import fig  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

VOXNM = np.array([16.0, 16.0, 45.0])
S = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str, "root_now": str})
S["cur"] = [(str(x.root_now) if pd.notna(x.root_now) and str(x.root_now) not in ("", "<NA>", "nan") else str(x.root)).split(".")[0]
            for x in S.itertuples()]
# ---- 1 cell body now
c = cave_client()
N = c.materialize.live_query("nuclei_v1_aedes", datetime.datetime.now(datetime.timezone.utc), filter_in_dict={"pt_root_id": [int(r) for r in S.cur.unique()]})
P = np.array([np.asarray(p, float) * (VOXNM if np.max(p) < 1e5 else 1.0) for p in N.pt_position]) / 1000.0
N = pd.DataFrame({"cur": N.pt_root_id.astype(str).to_numpy(), "um_LA": cKDTree(ol_meshes.mesh("LA_R")[0] / 1000.0).query(P)[0],
                  "um_LOP": cKDTree(ol_meshes.mesh("LOP_R")[0] / 1000.0).query(P)[0]})
n_nuc = N.groupby("cur").size()
one = N[N.cur.map(n_nuc) == 1].set_index("cur")
S["n_nuclei"] = S.cur.map(n_nuc).fillna(0).astype(int)
la, lop = S.cur.map(one.um_LA), S.cur.map(one.um_LOP)
# stricter since the evening of 2026-12-27 (tmp/soma_ratio_check.py): r = lobula plate distance / (lamina distance +
# lobula plate distance). Fly T2 / T2a / T3: 99% below 0.36; fly Tm / Mi: 1% below 0.3, 12% below 0.5. 'Nearer the
# lobula plate' (r < 0.5) let in Tm cells whose cell body sits beside the proximal medulla.
r = lop / (la + lop)
S["soma_r"] = r
now = np.where(la.isna(), "", np.where(r < 0.3, "proximal side (T-like)", np.where(r >= 0.5, "distal side (Tm-like)", "between")))
old = S.soma.where(S.soma != "no nucleus", "")
S["soma_then"] = S.soma
S["soma"] = np.where(now != "", now, np.where(S.n_nuclei == 0, old, ""))  # several nuclei now = undecided
S.loc[S.soma == "", "soma"] = "no nucleus"
print(f"cells {len(S)}; nuclei now on {int((S.n_nuclei > 0).sum())} cells ({int((S.n_nuclei > 1).sum())} with several); cell body side: {S.soma.value_counts().to_dict()}")
print("  changed against the search's checkpoint:", pd.crosstab(S.soma_then, S.soma).to_string().replace("\n", "\n  "))
# ---- 2 cable
sk = pickle.load(open(os.path.join(fig("misc"), "t2t3_tab_skels.pkl"), "rb"))
ME = FT.load_aedes("20261206")["faces"]["ME"]
thick = float(np.median(ME.T1 - ME.T0))
cm, d02 = [], []
for r in S.cur:
    s_ = sk.get(r)
    if s_ is None or s_.n_nodes < 5:
        cm.append(np.nan), d02.append(np.nan)
        continue
    d = ME.depth(s_.nodes[["x", "y", "z"]].to_numpy(float) / 1000.0)[0]
    cm.append(float(d.min())), d02.append(float(np.percentile(d, 2)))
S["cable_min"], S["bare_um"] = cm, (S.me_d05 - np.array(d02)) * thick
print(f"skeletons for {int(S.cable_min.notna().sum())} of {len(S)}")
exits = (S.cable_min < -0.05) | (S.bare_um >= 15)
t_side, tm_side = S.soma == "proximal side (T-like)", S.soma == "distal side (Tm-like)"
S["call"], S["call_why"] = "", ""
S.loc[tm_side, ["call", "call_why"]] = ["Tm", "soma on Tm side"]
S.loc[~tm_side & ~t_side & exits, ["call", "call_why"]] = ["Tm", "fiber leaves the medulla on the Tm side"]
S.loc[t_side & ~(S.cable_min < -0.25), "call"] = "T"
S.loc[t_side & (S.cable_min < -0.25), ["call", "call_why"]] = ["open", "soma on the T side, but a fiber leaves the medulla on the Tm side: two cells merged?"]
# ---- 3 wiring, where neither says anything
# the T-side score (tmp/aedes_t_side_score.py: wiring + layer features, trained on the pool's cells with a clear cell
# body side; cross-validated AUC 0.99): >= 0.7 = T, <= 0.3 = Tm, in between = open
W = pd.read_csv(os.path.join(TMP, "aedes_t_side_score.tsv"), sep="\t", usecols=["root", "t_side_score"], dtype={"root": str})
S["t_side_score"] = S.root.map(dict(zip(W.root, W.t_side_score)))
rest = S.call == ""
S.loc[rest & (S.t_side_score >= 0.7), "call"] = "T"
S.loc[rest & (S.t_side_score <= 0.3), ["call", "call_why"]] = ["Tm", "wired like the Tm cells"]
S.loc[rest & (S.call == ""), "call"] = "open"
S["decided_by"] = np.where(t_side | tm_side, "cell body", np.where(~rest, "cable", "wiring"))
pd.set_option("display.width", 250)
print(pd.crosstab([S.what, S.decided_by], S.call, margins=True).to_string())
print("\ncall by cell body side now:")
print(pd.crosstab(S.soma, S.call, margins=True).to_string())
out = sys.argv[1].replace(".tsv", "_call_v2.tsv")  # _call.tsv = the first call of 2026-12-27 (cell body 'nearer the lobula plate')
S.to_csv(out, sep="\t", index=False)
print("written", out)
