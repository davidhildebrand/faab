"""Would dendrite position support typing the T4/T5 input cells? Per input cell, its average position over the
dendrites it contacts (pairs with >= 3 synapses, per-pair median s clipped to -0.5..1.5; cells with >= K dendrites).
Fly (known types; figures/t4t5/fly_input_positions.parquet): how well does the per-cell average recover the published
tip / middle / base classes, as a function of K? Aedes (newest *_t4t5ld_input_positions.parquet): how reliable is the
per-cell average (split-half correlation over its dendrites), do the averages fall into groups (Gaussian mixtures, BIC),
and how do they relate to the coarse neuropil class of the input cell? No network.
Usage: t4t5_input_clusters.py [K=4]"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
CLIP = (-0.5, 1.5)
rng = np.random.default_rng(0)
FLY_CLASS = {"Mi9": "tip", "Tm9": "tip", "Mi1": "middle", "Tm3": "middle", "Tm1": "middle", "Tm2": "middle", "Tm4": "middle",
             "TmY15": "middle", "Mi4": "base", "C3": "base", "CT1": "base"}


def pairs(S, extra=()):
    E = S.groupby(["fam", "cell", "pre", *extra]).agg(n=("s", "size"), s=("s", "median")).reset_index()
    E = E[E.n >= 3]
    E["s"] = E.s.clip(*CLIP)
    return E


def split_half(E, k):
    """correlation between the averages of two random halves of each input cell's dendrites (cells with >= k)"""
    a, b = [], []
    for _, g in E.groupby("pre"):
        if len(g) >= k:
            x = rng.permutation(g.s.to_numpy())
            a.append(x[: len(x) // 2].mean())
            b.append(x[len(x) // 2:].mean())
    return (float(np.corrcoef(a, b)[0, 1]), len(a)) if len(a) >= 10 else (np.nan, len(a))


def gmm(x):
    x = np.asarray(x, float).reshape(-1, 1)
    out = {}
    for k in (1, 2, 3, 4):
        m = GaussianMixture(k, n_init=5, random_state=0).fit(x)
        out[k] = (m.bic(x), np.sort(m.means_.ravel()).round(2).tolist(), np.round(m.weights_[np.argsort(m.means_.ravel())], 2).tolist())
    best = min(out, key=lambda k: out[k][0])
    return best, out


F = pd.read_parquet(os.path.join(OUT, "fly_input_positions.parquet"))
F = F[F.axis == "branch"].assign(fam=lambda d: d.type.str[:2])
EF = pairs(F, extra=("pre_type",))
EF["cls"] = EF.pre_type.map(FLY_CLASS)
print("FLY (typed inputs): pair-level position by published class, median [IQR]:")
for fam in ("T4", "T5"):
    q = EF[(EF.fam == fam) & EF.cls.notna()]
    print(f"  {fam}: " + "; ".join(f"{c} {x.s.median():.2f} [{x.s.quantile(.25):.2f} to {x.s.quantile(.75):.2f}] (pairs {len(x)})" for c, x in q.groupby("cls")))
    for k in (1, 2, 3, 4, 6):
        M = q.groupby(["pre", "cls"]).s.agg(["mean", "size"]).reset_index()
        M = M[M["size"] >= k]
        if len(M) < 30:
            continue
        # nearest class median (medians from the pair level)
        med = q.groupby("cls").s.median()
        pred = M["mean"].map(lambda v: (med - v).abs().idxmin())
        acc = (pred == M.cls).mean()
        tb = M[M.cls.isin(["tip", "base"])]
        acc_tb = (tb["mean"].map(lambda v: (med[["tip", "base"]] - v).abs().idxmin()) == tb.cls).mean() if len(tb) >= 10 else np.nan
        print(f"     input cells with >= {k} dendrites: {len(M):5d}; class recovered from the average position alone {acc:.0%} "
              f"(3 classes; by chance about {(M.cls.value_counts(normalize=True) ** 2).sum():.0%}); tip vs base only {acc_tb:.0%}")
    r, n = split_half(EF[EF.fam == fam], 4)
    print(f"     split-half correlation of the per-cell average (cells with >= 4 dendrites, n {n}): {r:.2f}")

S = pd.read_parquet(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_input_positions.parquet")))[-1])
S["cell"], S["pre"] = S.cell.astype(str), S.pre.astype(str)
S = S.rename(columns={"type": "fam"})
EA = pairs(S)
P = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_input_pairs.tsv")))[-1], sep="\t", dtype={"pre": str})
cls_of = dict(zip(P.pre, P.cls))
EA["cls"] = EA.pre.map(cls_of).fillna("other")
print(f"\nAEDES: pairs {len(EA)}; input cells {EA.pre.nunique()}")
rows = []
for fam in ("T4", "T5"):
    q = EA[EA.fam == fam]
    cnt = q.groupby("pre").size()
    print(f"  {fam}: input cells by number of dendrites contacted (>= 3 synapses each): 1: {int((cnt == 1).sum())}, 2-3: {int(((cnt >= 2) & (cnt <= 3)).sum())}, "
          f"4-9: {int(((cnt >= 4) & (cnt <= 9)).sum())}, 10-29: {int(((cnt >= 10) & (cnt <= 29)).sum())}, 30+: {int((cnt >= 30).sum())}")
    for k in (4, 10):
        r, n = split_half(q, k)
        print(f"     split-half correlation of the per-cell average (cells with >= {k} dendrites, n {n}): {r:.2f}")
    M = q.groupby(["pre", "cls"]).s.agg(["mean", "size", "std"]).reset_index()
    M = M[M["size"] >= K]
    best, out = gmm(M["mean"])
    print(f"     per-cell averages of {len(M)} cells with >= {K} dendrites: 10 / 25 / 50 / 75 / 90% = {M['mean'].quantile([.1, .25, .5, .75, .9]).round(2).tolist()}")
    print(f"     Gaussian mixtures (BIC, means, weights): " + "; ".join(f"k={k}: {v[0]:.0f}, {v[1]}, {v[2]}" for k, v in out.items()) + f" -> best k = {best}")
    null = [gmm(rng.permutation(q.s.to_numpy())[: len(M) * 6].reshape(len(M), 6).mean(1))[0] for _ in range(5)]
    print(f"     same mixtures on shuffled pairs (6 random pairs per cell), best k over 5 tries: {null}")
    print(f"     histogram of per-cell averages, bins of 0.1 from -0.5: {np.histogram(M['mean'], np.arange(-0.5, 1.51, 0.1))[0].tolist()}")
    for c, x in M.groupby("cls"):
        if len(x) >= 8:
            print(f"        class '{c}': cells {len(x):4d}; average position median {x['mean'].median():.2f} [{x['mean'].quantile(.25):.2f} to {x['mean'].quantile(.75):.2f}]; "
                  f"dendrites per cell median {x['size'].median():.0f}")
    M["fam"] = fam
    rows.append(M)
pd.concat(rows).to_csv("/Users/davidh/Data/Vibe/FAAB/tmp/t4t5_input_cell_positions.tsv", sep="\t", index=False)
