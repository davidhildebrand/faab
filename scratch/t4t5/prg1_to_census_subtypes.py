"""Which census T4/T5 cells receive input from PR group 1, by subtype group? Paths as on the PRg1toT4T5 tab
(>= 3 synapses per connection): PR group 1 -> X -> Y -> T4/T5 (3 connections), also PR -> X -> T4/T5 (2). Sources: the
'group 1' rows of the PRs tab. X: not a PR of the group, not SeaTable glia. Y: the same, and not a census T4/T5 cell;
wide-field Y cells (>= WIDE census cells fed with >= 3 synapses) are counted separately. All synapses from the local
snapshot at one time (one CAVE catch-up). Subtype: the local group (L1..L4, cells within 8 columns of the home
column) and the depth class of every census cell (a < 1.5 um below the first layer, b 1.5-6, deep > 6).
Usage: prg1_to_census_subtypes.py BOOK.xlsx SEATABLE.tsv LOCAL_CALLS.tsv DEPTH.tsv [WIDE=40]"""
import datetime
import glob
import os
import re
import sys

import numpy as np
import openpyxl
import pandas as pd

from faab import synsnap
from faab.clients.cave import client as cave_client

book, st_path, local_path, depth_path = sys.argv[1:5]
WIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 40
OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
ID = re.compile(r"^\d{18}$")
wb = openpyxl.load_workbook(book)

# ---- sources: PR group 1
src, inside, hdr = [], False, None
for row in wb["PRs"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if not any(v):
        continue
    if "root_id_orig" in v:
        hdr = v
        continue
    if not any(ID.match(x) for x in v[:8]):
        first = next(x for x in v if x)
        inside = first == "group 1" or first.startswith("group 1 ")
        continue
    if inside and hdr:
        d = dict(zip(hdr, v))
        src.append(int(d["root_id_curr"] or d["root_id_orig"]))

# ---- census cells, their tab columns, the 19 targets
C = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_cells.tsv")))[-1], sep="\t", dtype=str).fillna("")
typ = dict(zip(C.root, C.type))
dist, status, head = {}, {}, None
for row in wb["T4T5s"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if "root_id_curr" in v and head is None:
        head = {h_: i for i, h_ in enumerate(v) if h_}
        dcol = next(i for h_, i in head.items() if h_.startswith("distance from PR group 1"))
    elif head and ID.fullmatch(v[head["root_id_orig"]] or ""):
        r = v[head["root_id_curr"]] or v[head["root_id_orig"]]
        status[r] = v[head["status"]]
        try:
            dist[r] = float(v[dcol])
        except (ValueError, IndexError):
            pass
targets, head = [], None
for row in wb["PRg1toT4T5"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if v[0] == "hop" and head is None:
        head = {h_: i for i, h_ in enumerate(v) if h_}
    elif head and v[0] == "PR+3":
        targets.append(v[head["root_id_curr"]] or v[head["root_id_orig"]])
S = pd.read_csv(st_path, sep="\t", dtype=str).fillna("")
glia = set(S.root_now[S.superclass.isin(["glia", "not_a_neuron"])].astype(np.int64))
lab = {int(r): " / ".join(x for x in (a, b, c, d) if x)
       for r, a, b, c, d in zip(S.root_now, S.superclass, S["class"], S.subclass, S.type) if r}
L = pd.read_csv(local_path, sep="\t", dtype={"root": str})
D = pd.read_csv(depth_path, sep="\t", dtype={"root": str})
local, below = dict(zip(L.root, L.group)), dict(zip(D.root, D.below))

# ---- edges at one time
census = [int(r) for r in C.root]
synsnap.refresh()
snap, client = synsnap.Snapshot(), cave_client()
T = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
print(f"PR group 1: {len(src)} PRs; census {len(census)} cells; targets {len(targets)}; synapses at {T:%Y-%m-%d %H:%M} UTC",
      flush=True)
f1 = snap.edges(pre=src, when=T, client=client)
f1 = f1[~f1.post.isin(src) & ~f1.post.isin(glia) & (f1.n >= 3)]
X = sorted(int(x) for x in set(f1.post))
f2 = snap.edges(pre=X, when=T, client=client)
b1 = snap.edges(post=census, when=T, client=client)
cset = set(census)
print(f"census cells with any input at this time (root still current): {b1.post.nunique()} of {len(census)}")
print(f"X (>= 3 synapses from a group-1 PR): {len(X)}, of them census T4/T5 {len(cset & set(X))}; SeaTable labels: "
      f"{pd.Series([lab.get(x, 'none') for x in X]).value_counts().head(8).to_dict()}")
e3 = b1[b1.n >= 3]
fan = e3.groupby("pre").post.nunique()
e2 = f2[(f2.n >= 3) & ~f2.post.isin(src) & ~f2.post.isin(glia) & ~f2.post.isin(cset)]
Y = sorted(set(e2.post) & set(e3.pre))
wide = {y for y in Y if fan.get(y, 0) >= WIDE}
print(f"Y (>= 3 from an X and >= 3 onto a census cell, not a census cell itself): {len(Y)}; census cells each feeds "
      f"(>= 3 synapses), 10 / 50 / 90 / 100%: {np.percentile([fan[y] for y in Y], [10, 50, 90, 100]).round(0).tolist()}; "
      f"wide-field (>= {WIDE} census cells): {len(wide)}")
for y in sorted(wide, key=lambda y: -fan[y]):
    print(f"    wide-field Y {y}: feeds {fan[y]} census cells; SeaTable {lab.get(y, 'none')}")

# ---- paths
rows = []
m2 = f1.merge(e3[e3.pre.isin(X)], left_on="post", right_on="pre", suffixes=("_1", "_3"))
for r in m2.itertuples():
    rows.append(dict(k=2, pr=r.pre_1, x=r.post_1, y=0, t=r.post_3, weakest=min(r.n_1, r.n_3), last=r.n_3, wide=False))
m = f1.merge(e2[e2.post.isin(Y)], left_on="post", right_on="pre", suffixes=("_1", "_2"))
m = m.merge(e3, left_on="post_2", right_on="pre")
for r in m.itertuples():
    rows.append(dict(k=3, pr=r.pre_1, x=r.post_1, y=r.post_2, t=r.post, weakest=min(r.n_1, r.n_2, r.n), last=r.n,
                     wide=r.post_2 in wide))
P = pd.DataFrame(rows)
P["t"] = P.t.astype(str)
print(f"\npaths: {len(P)} ({(P.k == 2).sum()} with 2 connections, {(P.k == 3).sum()} with 3, of those "
      f"{int(P.wide.sum())} through a wide-field Y)")


def per_cell(p):
    g = p.groupby("t")
    lastY = p.drop_duplicates(["t", "y", "x"]).drop_duplicates(["t", "y"]) if len(p) else p
    q = pd.DataFrame(dict(best_weakest=g.weakest.max(), n_paths=g.size(), n_PR=g.pr.nunique(), n_X=g.x.nunique(),
                          n_Y=g.y.nunique()))
    q["syn_from_Y"] = lastY.groupby("t")["last"].sum()
    return q


narrow3 = P[(P.k == 3) & ~P.wide]
R = per_cell(narrow3)
R2 = per_cell(P[P.k == 2])
Rw = per_cell(P[(P.k == 3) & P.wide])
A = pd.DataFrame(dict(root=C.root))
A["type"] = A.root.map(typ)
A["dist_cols"] = A.root.map(dist)
A["status"] = A.root.map(status).fillna("")
A["below"] = A.root.map(below)
A["depth_class"] = pd.cut(A.below, [-np.inf, 1.5, 6, np.inf], labels=["a", "b", "deep"]).astype(object)
A["local_group"] = A.root.map(local)
A["target"] = A.root.isin(targets)
A = A.merge(R.add_prefix("p3_"), left_on="root", right_index=True, how="left")
A["k2"] = A.root.isin(R2.index)
A["wide_only"] = A.root.isin(Rw.index) & A.p3_n_paths.isna()
A["reached"] = A.p3_n_paths.notna()
print(f"\ncontrol - the 19 targets: reached through an X and a narrow Y {int(A[A.target].reached.sum())} of {int(A.target.sum())}")
print(f"census cells reached (PR -> X -> narrow Y -> cell, >= 3 each): {int(A.reached.sum())} of {len(A)} "
      f"(T4 {int((A.reached & (A.type == 'T4')).sum())}, T5 {int((A.reached & (A.type == 'T5')).sum())}); "
      f"only through a wide-field Y: {int(A.wide_only.sum())}; with a 2-connection path: {int(A.k2.sum())}")
print(f"  distance from the home column of reached cells, 50 / 90 / 100%: "
      f"{A[A.reached].dist_cols.quantile([.5, .9, 1]).round(1).tolist()} columns")
print("\nreached cells by type x depth class (all census cells with a depth):")
print(pd.crosstab(A[A.reached].type, A[A.reached].depth_class.fillna("no depth")).to_string())
print("\nreached cells by type x local group (cells within 8 columns with a local call):")
print(pd.crosstab(A[A.reached & A.local_group.notna()].type, A[A.reached & A.local_group.notna()].local_group).to_string())
print("\nthe same, without the 19 targets:")
q = A[A.reached & A.local_group.notna() & ~A.target]
print(pd.crosstab(q.type, q.local_group).to_string())
print("\nreached cells with best path >= 5 synapses per connection, by type x local group:")
q = A[A.reached & A.local_group.notna() & (A.p3_best_weakest >= 5)]
print(pd.crosstab(q.type, q.local_group).to_string())
print("\nstatus of reached cells that are not targets: " + str(A[A.reached & ~A.target].status.replace("", "blank").value_counts().to_dict()))
A["call"] = A.local_group.map({"L1": "a-like", "L2": "b-like", "L3": "c-like", "L4": "d-like"})
A.loc[A.call.isna(), "call"] = A.depth_class.map({"a": "a-like (depth only)", "b": "b-like (depth only)",
                                                   "deep": "deep (c or d, depth only)"})
show = ["root", "type", "call", "below", "dist_cols", "status", "p3_best_weakest", "p3_n_PR", "p3_n_X", "p3_n_Y",
        "p3_syn_from_Y", "p3_n_paths"]
pd.set_option("display.width", 250)
for t in ("T4", "T5"):
    for g, nm in (("L1", "a-like"), ("L3", "c-like"), ("L4", "d-like")):
        q = A[A.reached & (A.type == t) & (A.local_group == g) & ~A.target].sort_values(
            ["p3_best_weakest", "p3_syn_from_Y"], ascending=False)
        print(f"\n{t} {nm} reached, not targets: {len(q)}; strongest 6:")
        print(q[show].head(6).round(1).to_string(index=False))
stamp = T.strftime("%Y%m%dd%H%M%StUTC")
A.sort_values(["reached", "p3_best_weakest", "p3_syn_from_Y"], ascending=False).to_csv(
    f"/Users/davidh/Data/Vibe/FAAB/tmp/{stamp}_prg1_to_census_subtypes.tsv", sep="\t", index=False)
P.to_csv(f"/Users/davidh/Data/Vibe/FAAB/tmp/{stamp}_prg1_to_census_paths.tsv", sep="\t", index=False)
print(f"\nwritten tmp/{stamp}_prg1_to_census_subtypes.tsv and _paths.tsv")
