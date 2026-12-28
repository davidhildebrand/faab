"""A collaborator's criteria for T2 / T2a / T3 (via David, 2026-12-27): soma location; strong inputs in M9/10
and strong outputs in Lo2; main inputs from the Mi / Tm cells that also feed T4 / T5. And the expectation that all
three types may be short (T3-like), reaching only the proximal half of the medulla.
 fly control   share of each T2 / T2a / T3 cell's input from the T4 / T5 input types (Mi1, Tm3, Mi4, Mi9, C3, TmY15,
               CT1; Tm1, Tm2, Tm4, Tm9), against other medulla -> lobula types; and whether the mix of those partners
               splits the three types (mixture, agreement with the type names)
 Aedes         the same for the pool: share of input from cells that input to T4 / T5 (two definitions: the motion
               run's T4 / T5 input candidates, and any cell with >= 20 synapses and >= 10% of its output onto T4 /
               T5 candidates), by soma side; then the T-wired cells: does their mix of T4 / T5-input partner groups
               (the run's shape clusters c01..) split them, and are such groups regional?
No network. Usage: t_cells_partners.py RUN SCAN.parquet -> tmp/t_cells_partners.tsv"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t2t3_search as TS  # noqa: E402
from common import run_dir  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

pd.set_option("display.width", 250)
T45IN = ["Mi1", "Tm3", "Mi4", "Mi9", "C3", "TmY15", "CT1", "Tm1", "Tm2", "Tm4", "Tm9"]


def mix(X, ks=(1, 2, 3, 4, 5)):
    Z = np.sqrt(np.clip(X, 0, None))  # shares -> square roots (keeps small shares visible)
    out = {}
    for k in ks:
        g = GaussianMixture(k, covariance_type="full", n_init=5, random_state=0, reg_covar=1e-3).fit(Z)
        out[k] = (g.bic(Z), g.predict(Z))
    return Z, out


# ---------------- fly
d = run_dir("fly")
FF = pd.read_csv(os.path.join(d, "t2_tm_features.tsv"), sep="\t", usecols=["id", "type", "pool"])
rows = []
for t in sorted(FF[FF.pool].type.unique()):
    p = os.path.join(d, f"percell_{t}_in.tsv")
    if not os.path.exists(p):
        continue
    I = pd.read_csv(p, sep="\t")
    tot = I.groupby("id").w.sum()
    W = I[I.ptype.isin(T45IN)].groupby(["id", "ptype"]).w.sum().unstack(fill_value=0).reindex(tot.index).fillna(0)
    W = W.reindex(columns=T45IN, fill_value=0).div(tot.clip(lower=1), axis=0)
    W["type"] = t
    rows.append(W)
W = pd.concat(rows)
W["t45in"] = W[T45IN].sum(axis=1)
W = W[W.index.isin(FF[FF.pool].id)]
print("FLY: share of a cell's input that comes from the T4 / T5 input types (median per type):")
m = W.groupby("type").t45in.median().sort_values(ascending=False)
print("  " + ", ".join(f"{t} {v:.2f}" for t, v in m.items()))
T = W[W.type.isin(["T2", "T2a", "T3"])]
print("  the three T types, median share from each partner type:")
print(T.groupby("type")[T45IN + ["t45in"]].median().round(3).to_string())
Z, M = mix(T[T45IN].to_numpy(float))
print("  mixture on the partner mix: BIC " + ", ".join(f"{k}: {v[0]:,.0f}" for k, v in M.items()))
for k in (2, 3, 4):
    print(f"  {k} groups: agreement with the types (adjusted Rand) {adjusted_rand_score(T.type, M[k][1]):.3f}; silhouette {silhouette_score(Z, M[k][1]):.2f}")
print(pd.crosstab(T.type, M[3][1]).to_string())

# ---------------- Aedes
run, scan = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(TMP, "aedes_t_side_score.tsv"), sep="\t", dtype={"root": str})
G = pd.read_csv(os.path.join(TMP, "t_cells_split.tsv"), sep="\t", dtype={"root": str})
R = pd.read_parquet(scan).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
t45 = set(R.index[R.t4t5_R])
K = pd.read_csv(os.path.join(run_dir(run), "clusters.tsv"), sep="\t")
K["new"] = K.cell.map(TS.carry(run, S))
K = K[K.new.notna()]
clu = dict(zip(K.new.astype("int64"), K.cluster))
names = sorted(set(clu.values()))
onto = S[S.post_root.isin(t45)].groupby("pre_root").size()
direct = set(onto.index[(onto >= 20) & (onto / R.n_out.reindex(onto.index).clip(lower=1) >= 0.10)]) - t45
print(f"\nAEDES: cells that input to T4 / T5: the run's candidates {len(clu):,} in {len(names)} shape groups; by the direct rule "
      f"(>= 20 synapses and >= 10% of output onto T4 / T5) {len(direct):,}; in both {len(direct & set(clu)):,}")
ids = set(P.root.astype("int64"))
I = S[S.post_root.isin(ids)]
tot = I.groupby("post_root").size()
A = pd.DataFrame(index=sorted(ids))
A["in_from_t45in_run"] = I[I.pre_root.isin(set(clu))].groupby("post_root").size().reindex(A.index).fillna(0) / tot.reindex(A.index).clip(lower=1)
A["in_from_t45in_direct"] = I[I.pre_root.isin(direct)].groupby("post_root").size().reindex(A.index).fillna(0) / tot.reindex(A.index).clip(lower=1)
Ic = I[I.pre_root.isin(set(clu))].assign(c=lambda x: x.pre_root.map(clu))
C = Ic.groupby(["post_root", "c"]).size().unstack(fill_value=0).reindex(A.index).fillna(0).reindex(columns=names, fill_value=0)
C = C.div(tot.reindex(A.index).clip(lower=1), axis=0)
A = A.join(C)
A.index = A.index.astype(str)
P = P.join(A, on="root")
grp = dict(zip(G.root, G.group))
second = G[G.me_in_prox < 0.4].group.value_counts().idxmax()
P["set"] = np.where(P.root.isin(set(G.root)), np.where(P.root.map(grp) == second, "T-wired, middle-layer inputs", "T-wired, proximal inputs (T3-like)"),
                    np.where(P.soma == "distal side (Tm-like)", "Tm-side soma", "other"))
print("  share of input from cells that input to T4 / T5, medians by set:")
g = P.groupby("set")
print(g[["in_from_t45in_run", "in_from_t45in_direct"] + names].median().round(3).assign(cells=g.size()).to_string())
from scipy.stats import mannwhitneyu  # noqa: E402
a = P[P.set.str.startswith("T-wired")].in_from_t45in_direct.to_numpy(float)
b = P[P.set == "Tm-side soma"].in_from_t45in_direct.to_numpy(float)
print(f"  T-wired against Tm-side by this share alone: AUC {mannwhitneyu(a, b).statistic / (len(a) * len(b)):.3f}")
# do the T3-like T-wired cells split by their partner mix?
Tm = P[P.set == "T-wired, proximal inputs (T3-like)"].copy()
use = [c for c in names if Tm[c].mean() >= 0.005]
print(f"\n  T-wired, proximal inputs: {len(Tm)} cells; partner groups used (mean share >= 0.5%): {use}")
Za, Ma = mix(Tm[use].to_numpy(float))
print("  mixture on the partner mix: BIC " + ", ".join(f"{k}: {v[0]:,.0f}" for k, v in Ma.items()))
for k in (2, 3, 4):
    lab = Ma[k][1]
    print(f"  {k} groups: sizes {np.bincount(lab).tolist()}; silhouette {silhouette_score(Za, lab):.2f}")
Tm["pgroup"] = Ma[3][1]
h = Tm.groupby("pgroup")
print("  3 groups, medians:")
print(h[use + ["in_from_t45in_direct", "n_in", "n_out", "lo_out_depth", "me_in_prox", "in_from_Mi1", "out_to_VPN"]].median().round(3).assign(cells=h.size()).to_string())
print("  lobula output depth (sevenths) per group:")
print(h[[f"lo_out_Lo{j}" for j in range(1, 8)]].mean().round(2).to_string())
print("  medulla input depth (tenths) per group:")
print(h[[f"me_in_M{j}" for j in range(6, 11)]].mean().round(2).to_string())
# regional? positions from the split table
pos = G.set_index("root")[["x", "y", "z"]]
Tm = Tm.join(pos, on="root")
ok = Tm.x.notna().to_numpy()
Q = Tm.loc[ok, ["x", "y", "z"]].to_numpy(float)


def within(lab):
    dd = []
    for v in np.unique(lab):
        q = Q[lab == v]
        if len(q) >= 10:
            dd.append(cKDTree(q).query(q, k=2)[0][:, 1])
    return np.median(np.concatenate(dd))


rng = np.random.default_rng(0)
for k in (2, 3):
    lab = Ma[k][1][ok]
    obs, sh = within(lab), np.array([within(rng.permutation(lab)) for _ in range(200)])
    print(f"  {k} groups: nearest neighbor of the same group {obs:.1f} um; shuffled labels {np.median(sh):.1f} um (5-95%: {np.percentile(sh, 5):.1f}-{np.percentile(sh, 95):.1f})")
P.to_csv(os.path.join(TMP, "t_cells_partners.tsv"), sep="\t", index=False)
print("written tmp/t_cells_partners.tsv")
