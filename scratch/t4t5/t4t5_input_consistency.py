"""Does an input cell sit at the same place on every T4/T5 dendrite it contacts? The basis for typing inputs by
dendrite position (David 2026-12-29: "is there any clustering that would support a typing step?"). The same statistic
in the fly (positive control, figures/t4t5/fly_input_positions.parquet, male optic lobe, typed inputs) and in Aedes
(newest *_t4t5ld_input_pairs.tsv): for pairs (dendrite, input cell) with >= 3 synapses, the pair's mean position s
along the dendrite's branch axis (0 base, 1 tips); eta^2 = share of the variance of s explained by which input CELL it
is, over input cells seen on >= 3 dendrites, against shuffled labels. Aedes also inside each subtype group of the
dendrite (CALLS.tsv) and for well-resolved dendrites only. No network. Usage: t4t5_input_consistency.py CALLS.tsv"""
import glob
import os
import sys

import numpy as np
import pandas as pd

OUT = "/Users/davidh/Data/Vibe/FAAB/faab/figures/t4t5"
CLIP = (-0.5, 1.5)
rng = np.random.default_rng(0)


def eta2(x, lab):
    lab = pd.factorize(lab)[0]
    n = np.bincount(lab)
    m = np.bincount(lab, x) / n
    return float((n * (m - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())


def test(E, by, col="s", n_shuf=200, min_dend=3):
    g = E.groupby(by)[col].transform("size")
    q = E[g >= min_dend]
    if q[by].nunique() < 5:
        return None
    x, lab = q[col].to_numpy(float), q[by].to_numpy()
    e = eta2(x, lab)
    null = np.array([eta2(x, rng.permutation(lab)) for _ in range(n_shuf)])
    return dict(pairs=len(q), groups=int(q[by].nunique()), eta2=e, null=float(np.median(null)), p=float((1 + (null >= e).sum()) / (1 + n_shuf)))


def show(name, r):
    print(f"   {name:58s} " + ("too few" if r is None else
          f"pairs {r['pairs']:6d}, input cells {r['groups']:5d}: eta^2 {r['eta2']:.2f} vs shuffled {r['null']:.2f} (p {r['p']:.3f})"))


# ---------------- fly
F = pd.read_parquet(os.path.join(OUT, "fly_input_positions.parquet"))
F = F[F.axis == "branch"]
print(f"FLY raw s per synapse: 1 / 25 / 50 / 75 / 99% = {F.s.quantile([.01, .25, .5, .75, .99]).round(2).tolist()} (heavy tails: the first "
      f"version of this test used pair MEANS and variance, which a few extreme values dominate; now per-pair MEDIANS, clipped to {CLIP})")
E = F.groupby(["cell", "type", "pre", "pre_type"]).agg(n=("s", "size"), s=("s", "median")).reset_index()
E = E[E.n >= 3]
E["s"] = E.s.clip(*CLIP)
E["fam"] = E.type.str[:2]
print(f"FLY: {E.cell.nunique()} dendrites, {len(E)} pairs (>= 3 synapses), {E.pre.nunique()} input cells of {E.pre_type.nunique()} types")
for fam in ("T4", "T5"):
    q = E[E.fam == fam]
    show(f"{fam}: by input CELL", test(q, "pre"))
    show(f"{fam}: by input TYPE", test(q, "pre_type"))
    for sub in sorted(q.type.unique()):
        show(f"   {sub} dendrites only: by input cell", test(q[q.type == sub], "pre"))
    top = q.pre_type.value_counts().head(8).index
    print("      per input type (pairs; median s [IQR]): " + "; ".join(
        f"{t} {len(x)}; {x.s.median():.2f} [{x.s.quantile(.25):.2f} to {x.s.quantile(.75):.2f}]" for t in top for x in [q[q.pre_type == t]]))
    # within one input type: does the individual cell matter beyond its type?
    for t in top[:4]:
        show(f"   within input type {t}: by input cell", test(q[q.pre_type == t], "pre"))

# ---------------- Aedes
cls_of = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_input_pairs.tsv")))[-1], sep="\t", dtype={"cell": str, "pre": str})
cls_of = dict(zip(cls_of.pre, cls_of.cls))
S = pd.read_parquet(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_input_positions.parquet")))[-1])
S["cell"], S["pre"] = S.cell.astype(str), S.pre.astype(str)
print(f"\nAEDES raw s per synapse: 1 / 25 / 50 / 75 / 99% = {S.s.quantile([.01, .25, .5, .75, .99]).round(2).tolist()}")
A = S.groupby(["type", "cell", "pre"]).agg(n=("s", "size"), s=("s", "median"), t=("t", "median")).reset_index()
A = A[A.n >= 3]
A["s"], A["t"] = A.s.clip(*CLIP), A.t.clip(-1.5, 1.5)
A["cls"] = A.pre.map(cls_of).fillna("other")
D = pd.read_csv(sorted(glob.glob(os.path.join(OUT, "*_t4t5ld_dendrites.tsv")))[-1], sep="\t", dtype={"root": str})
calls = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str}).drop_duplicates("root")
A = A.merge(D[["root", "n_den_nodes", "blen", "n_den"]], left_on="cell", right_on="root", how="left")
A = A.merge(calls[["root", "local_group", "depth_class", "dist_cols"]], left_on="cell", right_on="root", how="left", suffixes=("", "_c"))
A["g"] = A.local_group.map({"L1": "a", "L2": "b", "L3": "c", "L4": "d"})
print(f"\nAEDES: {A.cell.nunique()} dendrites, {len(A)} pairs (>= 3 synapses), {A.pre.nunique()} input cells; "
      f"synapses per pair median {A.n.median():.0f}; pairs per input cell median {A.groupby('pre').size().median():.0f}")
for fam in ("T4", "T5"):
    q = A[A.type == fam]
    show(f"{fam}: by input cell, all dendrites", test(q, "pre"))
    show(f"{fam}: by input cell, dendrites with >= 30 skeleton nodes", test(q[q.n_den_nodes >= 30], "pre"))
    show(f"{fam}: by input cell, pairs with >= 6 synapses", test(q[q.n >= 6], "pre"))
    for dc in ("a", "b", "deep"):
        show(f"   dendrites of depth class {dc}: by input cell", test(q[q.depth_class == dc], "pre"))
    for g in ("a", "b", "c", "d"):
        show(f"   dendrites of local group {g}-like: by input cell", test(q[q.g == g], "pre"))
    for cls in q.cls.value_counts().head(4).index:
        show(f"   input class '{cls}': by input cell", test(q[q.cls == cls], "pre"))
    # lateral coordinate t as well
    show(f"{fam}: lateral coordinate t, by input cell", test(q, "pre", col="t"))
    # how many dendrites does an input cell contact, and of how many subtype groups?
    k = q[q.g.notna()].groupby("pre").g.nunique()
    print(f"      input cells contacting local-patch dendrites: {len(k)}; of 1 / 2 / 3 / 4 subtype groups: {[int((k == i).sum()) for i in (1, 2, 3, 4)]}")
