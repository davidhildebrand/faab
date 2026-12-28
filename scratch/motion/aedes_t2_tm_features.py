"""Aedes: which connectivity and layer features tell T-side cells from Tm-side cells, where the cell body says which
is which? The wide T2 / T3 pool (figures/motion/<run>/t2t3_search_v2.tsv: 'soma' from the nucleus, nearer the lobula
plate = T, nearer the lamina = Tm), features named as in the fly table (tmp/fly_t2_tm_features.py):
 layers    medulla depth of the cell's input and output sites in tenths (M1..M10 here = depth bins, not fly layers),
           lobula depth of its outputs in sevenths
 partners  share of input from lamina cells (cells with most inputs in the lamina and most outputs in the medulla),
           from Mi1-like cells, share of output onto T4 / T5 candidates and onto cells that leave the optic lobe
No network. Usage: aedes_t2_tm_features.py RUN SCAN.parquet -> tmp/aedes_t2_tm_features.tsv"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
import t2t3_search as TS  # noqa: E402
from common import VOX, run_dir  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

run, scan = sys.argv[1], sys.argv[2]
d = run_dir(run)
P = pd.read_csv(os.path.join(d, "t2t3_search_v2.tsv"), sep="\t").set_index("root")
R = pd.read_parquet(scan).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
LABS = list(ol_meshes.FINE)
me, lo = LABS.index("ME_R"), LABS.index("LO_R")
pset = set(P.index)
I, O = S[S.post_root.isin(pset)], S[S.pre_root.isin(pset)]
print(f"pool {len(P)}; soma {P.soma.value_counts().to_dict()}; input synapses {len(I):,}, output synapses {len(O):,}", flush=True)
# partner classes from the scan
ni, no = R.n_in.clip(lower=1), R.n_out.clip(lower=1)
fine_out = R[[f"out_{L}" for L in LABS]].sum(axis=1)
lam = set(R.index[(R.n_in >= 30) & (R.in_LA_R / ni >= 0.5) & (R.out_ME_R / no >= 0.5)])
vpn = set(R.index[(R.n_out >= 30) & ((R.n_out - fine_out) / no >= 0.3) & ((R.in_LO_R + R.in_ME_R + R.in_LOP_R) / ni >= 0.5)])
t45 = set(R.index[R.t4t5_R])
K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
K["new"] = K.cell.map(TS.carry(run, S))
mi1 = set(K.new[K.cluster.isin(["c01", "c09"]) & K.new.notna()].astype("int64"))
print(f"partner classes at this checkpoint: lamina cells {len(lam):,}, Mi1-like {len(mi1):,}, T4 / T5 candidates {len(t45):,}, cells leaving the optic lobe {len(vpn):,}")
F = pd.DataFrame(index=P.index)
gi, go = I.groupby("post_root"), O.groupby("pre_root")
n_i, n_o = gi.size().reindex(P.index).fillna(0), go.size().reindex(P.index).fillna(0)
for name, cls in (("L", lam), ("Mi1", mi1), ("T4T5", t45), ("VPN", vpn)):
    F[f"in_from_{name}"] = I[I.pre_root.isin(cls)].groupby("post_root").size().reindex(P.index).fillna(0) / n_i.clip(lower=1)
    F[f"out_to_{name}"] = O[O.post_root.isin(cls)].groupby("pre_root").size().reindex(P.index).fillna(0) / n_o.clip(lower=1)
# depths
fr = FT.load_aedes(run)
snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
parts = []
for kind, T, key in (("in", I, "post_root"), ("out", O, "pre_root")):
    T = T[T.roi.isin([me, lo])]
    X = snap.static(T.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[T.id.to_numpy()].to_numpy(float) * VOX
    dep = np.full(len(T), np.nan)
    mm = (T.roi == me).to_numpy()
    dep[mm] = fr["faces"]["ME"].depth(X[mm])[0]
    dep[~mm] = fr["lo"].depth01(X[~mm])
    parts.append(pd.DataFrame({"cell": T[key].to_numpy(), "kind": kind, "me": mm, "depth": dep}))
    print(f"  {kind}: {len(T):,} sites placed", flush=True)
Z = pd.concat(parts)
Z["bin10"] = np.clip(np.floor(Z.depth * 10), 0, 9).astype(int)
Z["bin7"] = np.clip(np.floor(Z.depth * 7), 0, 6).astype(int)
for kind in ("in", "out"):
    z = Z[Z.me & (Z.kind == kind)]
    H = z.groupby(["cell", "bin10"]).size().unstack(fill_value=0).reindex(P.index).fillna(0)
    tot = H.sum(axis=1)
    F[f"me_{kind}_n"] = tot
    for k in range(10):
        F[f"me_{kind}_M{k + 1}"] = (H[k] if k in H else 0) / tot.clip(lower=1)
    F[f"me_{kind}_distal"] = sum(F[f"me_{kind}_M{k}"] for k in (1, 2, 3))
    F[f"me_{kind}_prox"] = sum(F[f"me_{kind}_M{k}"] for k in (8, 9, 10))
    z = Z[~Z.me & (Z.kind == kind)]
    H = z.groupby(["cell", "bin7"]).size().unstack(fill_value=0).reindex(P.index).fillna(0)
    tot = H.sum(axis=1)
    F[f"lo_{kind}_n"] = tot
    if kind == "out":
        for k in range(7):
            F[f"lo_out_Lo{k + 1}"] = (H[k] if k in H else 0) / tot.clip(lower=1)
        F["lo_out_depth"] = z.groupby("cell").depth.median().reindex(P.index)
F["n_in"], F["n_out"] = P.n_in, P.n_out
F["in_ME"], F["in_LO"] = P.in_ME_R / P.n_in.clip(lower=1), P.in_LO_R / P.n_in.clip(lower=1)
F["out_ME"], F["out_LO"] = P.out_ME_R / P.n_out.clip(lower=1), P.out_LO_R / P.n_out.clip(lower=1)
F["me_out_per_in"] = F.me_out_n / F.me_in_n.clip(lower=1)
F["lo_in_per_out"] = F.lo_in_n / F.lo_out_n.clip(lower=1)
F["out_per_in"] = F.n_out / F.n_in.clip(lower=1)
F["soma"], F["kind"], F["narrow"] = P.soma, P.kind, P.narrow
F.reset_index().to_csv(os.path.join(TMP, "aedes_t2_tm_features.tsv"), sep="\t", index=False)
feats = [c for c in F.columns if c not in ("soma", "kind", "narrow")]


def auc(a, b):
    from scipy.stats import mannwhitneyu
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return mannwhitneyu(a, b).statistic / (len(a) * len(b))


pd.set_option("display.width", 250)
tside, tmside = F.soma == "proximal side (T-like)", F.soma == "distal side (Tm-like)"
sets = {"all arbor shapes": slice(None), "T2-like arbor (distal + proximal)": F.kind == "distal + proximal (T2- or Tm-like)",
        "T2-like or other arbor": F.kind.isin(["distal + proximal (T2- or Tm-like)", "other (Tm-like)"]),
        "T2a-like arbor (mostly proximal)": F.kind == "mostly proximal (T2a-like)", "T3-like arbor (proximal only)": F.kind == "proximal only (T3-like)"}
for name, m in sets.items():
    G = F[m] if not isinstance(m, slice) else F
    A, B = G[G.soma == "proximal side (T-like)"], G[G.soma == "distal side (Tm-like)"]
    res = [(f, auc(A[f].to_numpy(float), B[f].to_numpy(float)), A[f].median(), B[f].median()) for f in feats]
    Rz = pd.DataFrame(res, columns=["feature", "auc", "T_side_median", "Tm_side_median"])
    Rz["sep"] = (Rz.auc - 0.5).abs()
    print(f"\n{name}: T-side {len(A)} cells against Tm-side {len(B)} cells; the best single features")
    print(Rz.sort_values("sep", ascending=False).head(14).drop(columns="sep").round(3).to_string(index=False))
