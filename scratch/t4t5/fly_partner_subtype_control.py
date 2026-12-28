"""Fly positive control for 'T4/T5 subtypes from lobula-plate output partners alone': the 480 typed fly T4a-d / T5a-d
(60 each, neuPrint optic-lobe:v1.1, cached), features = per-cell fractions of LOP outputs onto partners that get
input from >= FAN sampled cells, L2-normalized; k-means k = 2..8 (cosine silhouette), and at k = 4 the agreement with
the true a-d letter. Also with the partner table thinned (drop a share of each cell's synapses at random) to mimic
unattached Aedes fragments. No network. Usage: fly_partner_subtype_control.py [FAN]"""
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

FAN = int(sys.argv[1]) if len(sys.argv) > 1 else 10
d = "/Users/davidh/Data/Vibe/FAAB/faab/figures/motion/fly/"
O = pd.read_parquet(d + "t45_out.parquet")
O = O[O.reg == "LOP"]
typ = O.drop_duplicates("pre").set_index("pre").pre_type
print(f"fly: {O.pre.nunique()} cells with LOP outputs, {len(O):,} LOP output synapses, median per cell "
      f"{int(O.groupby('pre').size().median())}")


def run(O, label, seed=0):
    fan = O.groupby("post").pre.nunique()
    e = O[O.post.isin(fan[fan >= FAN].index)].groupby(["pre", "post"]).size().rename("n").reset_index()
    M = e.pivot_table(index="pre", columns="post", values="n", fill_value=0)
    M = M[M.sum(1) >= 10]
    X = M.to_numpy(float)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    sil = {}
    for k in range(2, 9):
        lab = KMeans(k, n_init=20, random_state=seed).fit_predict(X)
        sil[k] = round(silhouette_score(X, lab, metric="cosine"), 3)
    lab = KMeans(4, n_init=20, random_state=seed).fit_predict(X)
    t = typ.reindex(M.index)
    letter, fam = t.str[-1], t.str[:2]
    ct = pd.crosstab(letter.to_numpy(), lab)
    acc = ct.max(1).sum() / ct.to_numpy().sum()
    print(f"\n{label}: {len(M)} cells x {M.shape[1]} partners (fan >= {FAN}); silhouette by k {sil}")
    print(f"  k = 4 vs the true letter: ARI {adjusted_rand_score(letter, lab):.2f}, cells in their letter's main cluster "
          f"{acc:.0%}; each cluster holds T4 and T5: "
          + ", ".join(f"c{c} T4 {int(((lab == c) & (fam == 'T4').to_numpy()).sum())} / T5 "
                      f"{int(((lab == c) & (fam == 'T5').to_numpy()).sum())}" for c in range(4)))
    print(ct.to_string())


run(O, "all synapses")
rng = np.random.default_rng(0)
for keep in (0.5, 0.25, 0.12):
    run(O[rng.random(len(O)) < keep], f"{keep:.0%} of the synapses kept at random")
# partners dropped whole (unattached fragments = partners split into pieces): each partner cut into pieces
for pieces in (5, 20):
    P = O.copy()
    P["post"] = P.post.astype(str) + "_" + rng.integers(0, pieces, len(P)).astype(str)
    run(P, f"every partner cut into {pieces} random pieces")
