"""T2 / T3 candidates (figures/motion/20261206/t2t3_search.tsv, roots of checkpoint v585) against the PR group 1 home
column and the main PR group 1 -> T4/T5 pathway of the PRg1toT4T5 tab (PR+1, PR+2, PR+3 = the targets; T4T5-1 shown
apart). David 2026-12-23: "find the T2 T3 candidates closest to the 'home column line' and those that are connected
to the same cells in the PRg1toT4T5 main PRg1 to T4T5 targets connectivity pathway."
 distance   median distance of the cell's synapse sites in the right medulla and lobula from that neuropil's home
            column line, in columns (faab.partners.home_column; inputs at their post site, outputs at their pre site)
 wiring     today's synapses of the pathway cells (local copy, newest checkpoint) whose partner is a candidate; the
            candidate is recognized through the synapse id (the v585 optic-lobe scan), so no root lookups are needed
Candidates = 'proximal only (T3-like)', 'mostly proximal (T2a-like)', and 'distal + proximal (T2- or Tm-like)' cells
with the soma on the proximal (T cell) side. No CAVE. -> tmp/t2t3_home.tsv"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VOX, run_dir  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.partners import home_column as HC  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

d = run_dir("20261206")
# 2026-12-27 (v2): the wider search with the corrected cell body side. Candidates = every cell with its cell body on
# the T side (cell-body-first) + the cells already on the T2T3s tab (tmp/t2t3_status.tsv, the 506 of 2026-12-24).
T = pd.read_csv(os.path.join(d, "t2t3_search_v2.tsv"), sep="\t")
short = {"proximal only (T3-like)": "T3-like", "mostly proximal (T2a-like)": "T2a-like",
         "distal + proximal (T2- or Tm-like)": "T2-like", "other (Tm-like)": "other arbor"}
T["what"] = T.kind.map(short)
# v3 (2026-12-27 evening): + every T-wired cell (soma clearly on the T side, or T-side score >= 0.7; the short group
# and the middle-layer group of t_cells_split.py / t_cells_layers.py), 216 of which had no soma and were not listed
old = set(pd.read_csv(os.path.join(TMP, "t2t3_status_v2.tsv"), sep="\t", usecols=["root"], dtype={"root": "int64"}).root)
W = pd.read_csv(os.path.join(TMP, "t_cells_layers.tsv"), sep="\t", usecols=["root", "set", "t_side_score"], dtype={"root": "int64"})
W = W[W.set.str.startswith("T-wired")].set_index("root")
T["on_tab"] = T.root.isin(old)
T["t_group"] = T.root.map(W.set.map({"T-wired, proximal inputs (T3-like)": "short", "T-wired, middle-layer inputs": "middle"})).fillna("")
T = T[T.on_tab | (T.soma == "proximal side (T-like)") | (T.t_group != "")].set_index("root")
print(f"on the tab {int(T.on_tab.sum())} of {len(old)}; new cells {int((~T.on_tab).sum())}; T-wired groups {T.t_group.replace('', '(none)').value_counts().to_dict()}")
print(f"candidates: {T.what.value_counts().to_dict()}; soma {T.soma.value_counts().to_dict()}")
cand = set(T.index)

scan = os.path.join(REPO, "figures/t4t5/20261208d205634tUTC_ol_roi_scan_syn.parquet")
S = pq.read_table(scan).to_pandas()
labs = list(ol_meshes.FINE)
mine = S[S.pre_root.isin(cand) | S.post_root.isin(cand)]
print(f"scan v585: {len(S):,} synapses; with a candidate {len(mine):,}", flush=True)

# ---- distance from the home column
lines, col_um, meta = HC.load()
print("home column lines:", os.path.basename(meta["path"]))
snap = synsnap.Snapshot(log=lambda *_: None)
keep = mine[mine.roi.isin([labs.index("ME_R"), labs.index("LO_R")])]
st = snap.static(keep.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z", "post_x", "post_y", "post_z"]).set_index("id")
rows = []
for side, other in (("pre", "post"), ("post", "pre")):
    k = keep[keep[f"{side}_root"].isin(cand)]
    P = st.loc[k.id.to_numpy(), [f"{side}_x", f"{side}_y", f"{side}_z"]].to_numpy(float) * VOX
    lab = np.array(labs, dtype=object)[k.roi.to_numpy()]
    rows.append(pd.DataFrame(dict(cell=k[f"{side}_root"].to_numpy(), np=lab, dist=HC.distance(P, lab, lines, col_um),
                                  um=HC.distance(P, lab, lines, None))))
D = pd.concat(rows)
T["dist_cols"] = D.groupby("cell").dist.median()
T["dist_um"] = D.groupby("cell").um.median()  # what the T2T3s tab lists since 2026-12-29 (to the nearest 25 um)
T["dist_ME"] = D[D.np == "ME_R"].groupby("cell").dist.median()
T["dist_LO"] = D[D.np == "LO_R"].groupby("cell").dist.median()
T["sites"] = D.groupby("cell").size()

# ---- the pathway cells (today's roots on the sheet)
wb = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(TMP, "*_patched_full.xlsx")))[-1]
P = pd.ExcelFile(wb).parse("PRg1toT4T5", header=None, dtype=str).fillna("")
hdr, low, path = None, False, {}
for _, r in P.iterrows():
    v = r[0]
    if v == "hop":
        hdr = r.tolist()
    elif v.startswith("LOW PRIORITY") or v.startswith("revised"):
        low = True
    elif v in ("PR+1", "PR+2", "PR+3", "T4T5-1") and hdr and not low:
        c = r[hdr.index("root_id_curr")]
        if re.fullmatch(r"\d{15,20}", c):
            path.setdefault(int(c), v)
hop = pd.Series(path)
print(f"pathway cells ({os.path.basename(wb)}): {hop.value_counts().to_dict()}")
ids = [int(x) for x in hop.index]
O = snap.synapses(pre=ids)[["id", "pre_root", "post_root"]]
I = snap.synapses(post=ids)[["id", "pre_root", "post_root"]]
# inner merges on the synapse id keep the 18-digit roots as integers (a reindex would turn them into floats)
old = mine[["id", "pre_root", "post_root"]].rename(columns={"pre_root": "old_pre", "post_root": "old_post"})
a = O.merge(old, on="id")          # pathway cell -> candidate (the candidate is the post side at v585)
a = pd.DataFrame(dict(id=a.id, cand=a.old_post, path=a.pre_root, now=a.post_root, way="from"))
b = I.merge(old, on="id")          # candidate -> pathway cell
b = pd.DataFrame(dict(id=b.id, cand=b.old_pre, path=b.post_root, now=b.pre_root, way="onto"))
W = pd.concat([a, b])
W = W[W.cand.isin(cand)].copy()
W["hop"] = W.path.map(hop)
print(f"today's synapses between pathway cells and candidates: {len(W):,}")
cnt = W.groupby(["cand", "way", "hop"]).size().unstack(["way", "hop"], fill_value=0)
cnt.columns = [f"{w}_{h}" for w, h in cnt.columns]
T = T.join(cnt).fillna({c: 0 for c in cnt.columns})
for c in cnt.columns:
    T[c] = T[c].astype(int)
# connections of >= 3 synapses (the sheet's rule), which pathway cells
pair = W.groupby(["cand", "way", "path"]).size().rename("n").reset_index()
pair["hop"] = pair.path.map(hop)
strong = pair[pair.n >= 3]
def listing(way):
    out = {}
    for c, g in strong[strong.way == way].groupby("cand"):
        out[c] = "; ".join(f"{h} {int(p)} ({n})" for h, p, n in sorted(zip(g.hop, g.path, g.n), key=lambda x: -x[2]))
    return pd.Series(out, dtype=object)


T["strong_in"] = listing("from")
T["strong_out"] = listing("onto")
T["n_strong_main"] = strong[strong.hop.isin(["PR+1", "PR+2", "PR+3"])].groupby("cand").path.nunique()
T["n_strong_main"] = T.n_strong_main.fillna(0).astype(int)
T["n_strong_t4t5_1"] = strong[strong.hop == "T4T5-1"].groupby("cand").path.nunique()
T["n_strong_t4t5_1"] = T.n_strong_t4t5_1.fillna(0).astype(int)
main = [c for c in cnt.columns if c.split("_")[1] in ("PR+1", "PR+2", "PR+3")]
T["syn_main"] = T[main].sum(axis=1)
# today's root of each candidate, where the pathway rows show it (the root holding most of those synapses)
now = W.groupby(["cand", "now"]).size().rename("n").reset_index().sort_values("n", ascending=False).drop_duplicates("cand")
T["root_now_guess"] = now.set_index("cand").now.astype("Int64")
T = T.sort_values("dist_cols")
T.to_csv(os.path.join(TMP, "t2t3_home_v3.tsv"), sep="\t")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
show = ["what", "soma", "dist_cols", "dist_ME", "dist_LO", "sites", "syn_main", "n_strong_main", "n_strong_t4t5_1"]
print(f"\ndistance from the home column (columns): quantiles 5/25/50 {T.dist_cols.quantile([.05, .25, .5]).round(1).tolist()}; "
      f"within 1 column {int((T.dist_cols <= 1).sum())}, within 2 {int((T.dist_cols <= 2).sum())}, within 3 {int((T.dist_cols <= 3).sum())}")
print("\nTHE 25 CLOSEST:")
print(T.head(25)[show].round(2).to_string())
print("\nby kind, within 2 columns:", T[T.dist_cols <= 2].what.value_counts().to_dict())
Wd = T[T.n_strong_main >= 1].sort_values("syn_main", ascending=False)
print(f"\nWIRED TO THE MAIN PATHWAY (>= 3 synapses with at least one PR+1 / PR+2 / PR+3 cell): {len(Wd)} "
      f"({Wd.what.value_counts().to_dict()}); their distance: median {Wd.dist_cols.median():.1f} columns, within 3 "
      f"{int((Wd.dist_cols <= 3).sum())}")
print(Wd[show + ["strong_in", "strong_out"]].round(2).head(40).to_string())
print("\nsynapse totals by direction and stage (all candidates):")
print(T[cnt.columns].sum().to_string())
print("\nsynapses with the main pathway against distance:")
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 999)):
    g = T[(T.dist_cols > lo) & (T.dist_cols <= hi)]
    print(f"   {lo}-{hi} columns: {len(g):4d} cells; with any pathway synapse {(g.syn_main > 0).mean():.2f}; with a >= 3 "
          f"synapse connection {(g.n_strong_main > 0).mean():.2f}; synapses per cell {g.syn_main.mean():.1f}")
