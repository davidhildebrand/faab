"""Do the T-wired cells of the Aedes right optic lobe split into types, as the fly's T2 / T2a / T3 do?
 fly control   the same kind of features (medulla input layers, lobula output layers, Mi1 / lamina input, output
               onto cells leaving the lobe, share of outputs in the medulla, sizes) on fly T2 + T2a + T3: does an
               unsupervised mixture find three groups, and do they match the types?
 Aedes         T-wired cells = soma clearly on the T side, or no clear soma and T-side score >= 0.7
               (tmp/aedes_t_side_score.tsv); same features, same mixture; how many groups the data support, what the
               groups look like, and whether cells of one group avoid each other in the medulla (one per column)
               more than cells of shuffled groups do.
No network. Usage: t_cells_split.py RUN SCAN.parquet -> tmp/t_cells_split.tsv"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import VOX, run_dir  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

LAY = [f"me_in_M{k}" for k in range(1, 11)] + [f"lo_out_Lo{k}" for k in range(1, 8)]
WIRE = ["in_from_Mi1", "in_from_L", "out_to_VPN", "out_ME", "lo_in_per_out"]
pd.set_option("display.width", 250)


def table(F):
    X = F[LAY + WIRE].fillna(0).copy()
    X["log_in"], X["log_out"] = np.log10(F.n_in.clip(lower=1)), np.log10(F.n_out.clip(lower=1))
    Z = StandardScaler().fit_transform(X.to_numpy(float))
    return PCA(n_components=8, random_state=0).fit_transform(Z)


def mixtures(Z, ks=range(1, 7)):
    out = {}
    for k in ks:
        g = GaussianMixture(k, covariance_type="full", n_init=5, random_state=0, reg_covar=1e-3).fit(Z)
        out[k] = (g.bic(Z), g.predict(Z))
    return out


# ---------------- fly control
Ff = pd.read_csv(os.path.join(run_dir("fly"), "t2_tm_features.tsv"), sep="\t")
Ff = Ff[Ff.type.isin(["T2", "T2a", "T3"]) & Ff.pool].reset_index(drop=True)
Zf = table(Ff)
M = mixtures(Zf)
print(f"FLY control: {len(Ff)} cells (T2 {int((Ff.type == 'T2').sum())}, T2a {int((Ff.type == 'T2a').sum())}, T3 {int((Ff.type == 'T3').sum())})")
print("  BIC by number of groups: " + ", ".join(f"{k}: {v[0]:,.0f}" for k, v in M.items()))
for k in (2, 3, 4):
    lab = M[k][1]
    print(f"  {k} groups: agreement with the types (adjusted Rand, 1 = identical) {adjusted_rand_score(Ff.type, lab):.3f}; silhouette {silhouette_score(Zf, lab):.2f}")
print(pd.crosstab(Ff.type, M[3][1]).to_string())

# ---------------- Aedes
F = pd.read_csv(os.path.join(TMP, "aedes_t_side_score.tsv"), sep="\t", dtype={"root": str})
tw = (F.soma == "proximal side (T-like)") | (F.soma.isin(["no nucleus", "between"]) & (F.t_side_score >= 0.7))
A = F[tw].reset_index(drop=True)
print(f"\nAEDES: T-wired cells {len(A)} (soma clearly on the T side {int((A.soma == 'proximal side (T-like)').sum())}, by score {int((A.soma != 'proximal side (T-like)').sum())}); "
      f"by arbor {A.arbor.value_counts().to_dict()}")
Za = table(A)
Ma = mixtures(Za)
print("  BIC by number of groups: " + ", ".join(f"{k}: {v[0]:,.0f}" for k, v in Ma.items()))
for k in (2, 3, 4):
    lab = Ma[k][1]
    print(f"  {k} groups: sizes {np.bincount(lab).tolist()}; silhouette {silhouette_score(Za, lab):.2f}")
kbest = min(Ma, key=lambda k: Ma[k][0])
print(f"  the data support {kbest} group(s) best (lowest BIC)")
# positions: median medulla site of each cell, slid along its column to one depth
S = pq.read_table(sys.argv[2].replace(".parquet", "_syn.parquet")).to_pandas()
LABS = list(ol_meshes.FINE)
ids = set(A.root.astype("int64"))
I = S[S.post_root.isin(ids) & (S.roi == LABS.index("ME_R"))]
snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
X = snap.static(I.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id").loc[I.id.to_numpy()].to_numpy(float) * VOX
pos = pd.DataFrame(X, columns=["x", "y", "z"]).assign(cell=I.post_root.to_numpy()).groupby("cell").median()
ME = FT.load_aedes(sys.argv[1])["faces"]["ME"]
Pm = ME.slide(pos.to_numpy(float), d_ref=0.7)
pos = pd.DataFrame(Pm, index=pos.index.astype(str), columns=["x", "y", "z"])
A = A.join(pos, on="root")
ok = A.x.notna().to_numpy()
P = A.loc[ok, ["x", "y", "z"]].to_numpy(float)
nn_all = cKDTree(P).query(P, k=2)[0][:, 1]
print(f"\n  positions for {int(ok.sum())} cells; nearest T-wired neighbor, all cells pooled: median {np.median(nn_all):.1f} um")


def within(lab):
    d = []
    for g in np.unique(lab):
        Q = P[lab == g]
        if len(Q) >= 10:
            d.append(cKDTree(Q).query(Q, k=2)[0][:, 1])
    return np.median(np.concatenate(d))


rng = np.random.default_rng(0)
for k in sorted({2, 3, kbest} - {1}):
    lab = Ma[k][1][ok]
    obs = within(lab)
    sh = np.array([within(rng.permutation(lab)) for _ in range(200)])
    print(f"  {k} groups: nearest neighbor of the SAME group median {obs:.1f} um; with shuffled group labels {np.median(sh):.1f} um "
          f"(95% of shuffles below {np.percentile(sh, 95):.1f}); same-group cells are {'farther apart than chance: they avoid each other' if obs > np.percentile(sh, 95) else 'no farther apart than chance'}")
k = 3 if kbest < 2 else max(2, min(kbest, 4))
A["group"] = Ma[k][1]
cols = ["n_in", "n_out", "me_in_prox", "me_in_distal", "lo_out_depth", "in_from_Mi1", "in_from_L", "out_to_VPN", "out_ME", "me_out_n", "t_side_score"]
A["me_in_peak"] = A[[f"me_in_M{j}" for j in range(1, 11)]].to_numpy(float).argmax(axis=1) + 1
A["lo_out_peak"] = A[[f"lo_out_Lo{j}" for j in range(1, 8)]].to_numpy(float).argmax(axis=1) + 1
g = A.groupby("group")
print(f"\n  the {k} groups (medians):")
print(g[cols + ["me_in_peak", "lo_out_peak"]].median().round(3).assign(cells=g.size()).to_string())
print("\n  groups by arbor label and soma:")
print(pd.crosstab(A.group, A.arbor).to_string())
print(pd.crosstab(A.group, A.soma).to_string())
print("\n  medulla input depth (share of inputs per tenth of the medulla, distal -> proximal) and lobula output depth (sevenths), per group:")
print(g[[f"me_in_M{j}" for j in range(1, 11)]].mean().round(2).to_string())
print(g[[f"lo_out_Lo{j}" for j in range(1, 8)]].mean().round(2).to_string())
A.to_csv(os.path.join(TMP, "t_cells_split.tsv"), sep="\t", index=False)
print("written tmp/t_cells_split.tsv")
