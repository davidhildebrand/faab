"""Aedes T4/T5 subtypes from lobula-plate output partners (the method that recovers T4a-d / T5a-d exactly in the fly:
tmp/fly_partner_subtype_control.py), then where the PR+3 targets and the cells near the home column fall.

Cells: the T4T5s census of BOOK (newest t4t5ld gather: out / in / cells). Features: per-cell fractions of LOP_R
outputs onto partners that get LOP input from >= FAN census cells, L2-normalized. k-means k = 2..8 (cosine
silhouette); K clusters; per cell a margin (cosine to its own centre - to the next); checks: T4 + T5 in every cluster,
lobula-plate depth per cluster (newest t4t5ld layers), stability over seeds and over random halves of the partners,
local mixing (same-cluster share among the 12 nearest same-type cells by dendrite position vs shuffled labels).
Clusters are lettered by depth order from the lobula side (fly: a 0.83, b 0.57, c 0.46, d 0.11) - a NAME BY ORDER.
No network. Usage: t4t5_subtype_calls.py BOOK.xlsx [FAN] [K]"""
import glob
import os
import re
import sys

import numpy as np
import openpyxl
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
book = sys.argv[1]
FAN = int(sys.argv[2]) if len(sys.argv) > 2 else 50
K = int(sys.argv[3]) if len(sys.argv) > 3 else 4
newest = lambda tag: sorted(glob.glob(os.path.join(OUT, f"*_t4t5ld_{tag}")))[-1]  # noqa: E731
out = pd.read_parquet(newest("out.parquet"))
inp = pd.read_parquet(newest("in.parquet"))
C = pd.read_csv(newest("cells.tsv"), sep="\t", dtype=str).fillna("")
L = pd.read_csv(newest("layers.tsv"), sep="\t", dtype={"root": str})
stamp = os.path.basename(newest("out.parquet"))[:19]
print(f"gather {stamp}; layers {os.path.basename(newest('layers.tsv'))[:19]}; census cells {len(C)} ({C.type.value_counts().to_dict()})")
typ, conf, depth = dict(zip(C.root, C.type)), dict(zip(C.root, C.confidence)), dict(zip(L.root, L.depth))

lop = out[out.region == "LOP_R"]
census = set(int(r) for r in C.root)
fan = lop.groupby("post_root").pre_root.nunique()
big = fan[fan >= FAN].index
print(f"LOP outputs {len(lop):,}; partners with input from >= {FAN} census cells: {len(big)} "
      f"({lop.post_root.isin(big).mean():.0%} of the LOP outputs; {len(set(big) & census)} of them are census T4/T5 themselves)")
e = lop[lop.post_root.isin(big)].groupby(["pre_root", "post_root"]).size().rename("n").reset_index()
M = e.pivot_table(index="pre_root", columns="post_root", values="n", fill_value=0)
M.index = M.index.astype(str)
M = M[M.sum(1) >= 10]
X = M.to_numpy(float)
X = X / np.linalg.norm(X, axis=1, keepdims=True)
print(f"cells with >= 10 outputs onto those partners: {len(M)} of {len(C)}")
sil = {}
for k in range(2, 9):
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    sil[k] = round(silhouette_score(X, lab, metric="cosine", sample_size=min(2500, len(X)), random_state=0), 3)
print("cosine silhouette by k:", sil)
km = KMeans(K, n_init=20, random_state=0).fit(X)
lab = km.labels_
cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
S = X @ cen.T
top2 = np.sort(S, axis=1)[:, -2:]
G = pd.DataFrame(dict(root=M.index, cl=lab, margin=top2[:, 1] - top2[:, 0], n_big=M.sum(1).to_numpy()))
G["sil"] = silhouette_samples(X, lab, metric="cosine")
G["type"], G["confidence"], G["depth"] = G.root.map(typ), G.root.map(conf), G.root.map(depth)
# stability
aris = [adjusted_rand_score(lab, KMeans(K, n_init=5, random_state=s).fit_predict(X)) for s in range(1, 6)]
rng = np.random.default_rng(0)
halves = []
for _ in range(5):
    cols = rng.random(X.shape[1]) < 0.5
    a, b = X[:, cols], X[:, ~cols]
    ok = (np.linalg.norm(a, axis=1) > 0) & (np.linalg.norm(b, axis=1) > 0)
    a, b = a[ok] / np.linalg.norm(a[ok], axis=1, keepdims=True), b[ok] / np.linalg.norm(b[ok], axis=1, keepdims=True)
    halves.append(adjusted_rand_score(KMeans(K, n_init=5, random_state=0).fit_predict(a),
                                      KMeans(K, n_init=5, random_state=0).fit_predict(b)))
print(f"k = {K}: agreement between seeds ARI {np.mean(aris):.2f}; between two random halves of the partners ARI "
      f"{np.mean(halves):.2f} (min {np.min(halves):.2f})")
# letters by depth order from the lobula side
order = G.groupby("cl").depth.median().sort_values(ascending=False).index.tolist()
letter = {c: "abcd"[i] if K == 4 else str(i + 1) for i, c in enumerate(order)}
G["subtype"] = G.cl.map(letter)
print("clusters by lobula-plate depth (lobula side first):")
for c in order:
    q = G[G.cl == c]
    tops = M.loc[q.root].sum().sort_values(ascending=False)
    print(f"  {letter[c]}-like: T4 {int((q.type == 'T4').sum())}, T5 {int((q.type == 'T5').sum())}; depth median "
          f"{q.depth.median():.2f} [{q.depth.quantile(.25):.2f}-{q.depth.quantile(.75):.2f}]; margin median {q.margin.median():.2f}; "
          f"top partners {', '.join(str(int(p)) for p in tops.index[:3])}")
# the big partners: which cluster feeds each (purity)
feed = e.assign(cl=e.pre_root.astype(str).map(dict(zip(G.root, G.subtype)))).dropna(subset=["cl"])
pur = feed.groupby(["post_root", "cl"]).n.sum().unstack(fill_value=0)
share = pur.max(1) / pur.sum(1)
print(f"big partners: share of their census input from ONE cluster: median {share.median():.2f}; >= 0.8 for "
      f"{(share >= 0.8).mean():.0%} of {len(share)}; (4 equal clusters by chance 0.25)")
# local mixing by dendrite position
reg = {"T4": "ME_R", "T5": "LO_R"}
for t in ("T4", "T5"):
    den = inp[inp.region == reg[t]].groupby("post_root")[["x", "y", "z"]].mean()
    den.index = den.index.astype(str)
    q = G[(G.type == t) & G.root.isin(den.index)]
    P = den.loc[q.root].to_numpy(float)
    _, j = cKDTree(P).query(P, k=13)
    labs = q.subtype.to_numpy()
    same = (labs[j[:, 1:]] == labs[:, None]).mean()
    sh = np.mean([(rng.permutation(labs)[j[:, 1:]] == labs[:, None]).mean() for _ in range(20)])
    d12 = np.linalg.norm(P[j[:, 12]] - P, axis=1)
    print(f"local mixing, {t} ({len(q)} cells): same-cluster share among the 12 nearest {t} dendrites {same:.2f} "
          f"(shuffled labels {sh:.2f}; 1.00 = clusters are places); 12th neighbor at a median {np.median(d12):.1f} um")

# the book: PR+3 targets and the T4T5s distance column
wb = openpyxl.load_workbook(book)
ID = re.compile(r"\d{18}")
targets, head = [], None
for row in wb["PRg1toT4T5"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if v[0] == "hop" and head is None:
        head = {h: i for i, h in enumerate(v) if h}
    elif head and v[0] == "PR+3":
        targets.append(dict(root=v[head["root_id_curr"]] or v[head["root_id_orig"]], annotation=v[head["annotation"]],
                            status=v[head["status"]]))
T = pd.DataFrame(targets)
dist, head = {}, None
for row in wb["T4T5s"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if "root_id_curr" in v and head is None:
        head = {h: i for i, h in enumerate(v) if h}
        dcol = next(i for h, i in head.items() if h.startswith("distance from PR group 1"))
    elif head and ID.fullmatch(v[head["root_id_orig"]] or ""):
        r = v[head["root_id_curr"]] or v[head["root_id_orig"]]
        try:
            dist[r] = float(v[dcol])
        except (ValueError, IndexError):
            pass
G["dist_cols"] = G.root.map(dist)
C["dist_cols"] = C.root.map(dist)
print(f"\nT4T5s rows with a distance from the home column: {len(dist)}")
g = G.set_index("root")
print(f"\nPR+3 targets: {len(T)}")
T["type"] = T.annotation.str.extract(r"(T[45])")[0]
for k in ("subtype", "margin", "sil", "depth", "n_big", "dist_cols"):
    T[k] = T.root.map(g[k]) if k in g else np.nan
T["dist_cols"] = T.root.map(dist)
T["in_census"] = T.root.isin(set(C.root))
print(T.sort_values(["type", "subtype"]).round(2).to_string(index=False))
print("\nPR+3 targets by type x subtype:")
print(pd.crosstab(T.type.fillna("?"), T.subtype.fillna("not called")).to_string())
for lim in (1, 2, 3, 5):
    q = G[G.dist_cols <= lim]
    n_all = int((C.dist_cols.astype(float) <= lim).sum())
    print(f"\ncensus cells within {lim} column(s) of the home column: {n_all}, with a subtype call {len(q)}")
    if len(q):
        print(pd.crosstab(q.type, q.subtype).to_string())
G.to_csv(f"/Users/davidh/Data/Vibe/FAAB/tmp/{stamp}_t4t5_subtype_calls.tsv", sep="\t", index=False)
T.to_csv(f"/Users/davidh/Data/Vibe/FAAB/tmp/{stamp}_t4t5_subtype_targets.tsv", sep="\t", index=False)
print(f"\nwritten tmp/{stamp}_t4t5_subtype_calls.tsv, _t4t5_subtype_targets.tsv")
