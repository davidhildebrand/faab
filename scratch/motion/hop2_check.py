"""Checks of the T4/T5 input typing (#3 / #5 of the motion-literature plan; David 2026-12-07: "work on #3 sorting" =
sort the cells feeding T4 into Mi1-, Mi4-, Mi9-like groups by their position on the dendrite and their lamina inputs).
Network-free; reads figures/motion/<run>/feat_aedes.parquet, hop2_types.tsv, feat_fly.parquet.

  1. counts and geometry of each called type: cells, share with a medulla / lobula part, mean position on the T4 /
     T5 dendrite (0 base, 1 tips), medulla output depth; next to the same numbers for the fly types
  2. the independent check - lamina inputs. The classifier ('base' features) does not see which lamina cells feed a
     cell. In the fly: Mi1 and Tm3 listen to L1, Mi4 to L5, Mi9 and Tm9 to L3, Tm1 / Tm2 / Tm4 to L2 (Takemura 2017,
     10.7554/eLife.24394; Shinomiya 2019, 10.7554/eLife.40025). For the Aedes cells of each called type that lie
     where LMCs are labeled (>= MIN_LMC synapses from labeled L1-L5): the share of their labeled-LMC input from each
     of L1 .. L5, and the top source, next to the fly's
Usage: hop2_check.py RUN"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402

KEY = ["Mi1", "Tm3", "Mi4", "Mi9", "C3", "Tm1", "Tm2", "Tm4", "Tm9", "TmY15", "Mi10"]
LS = ["L1", "L2", "L3", "L4", "L5"]
MIN_LMC = 5


def lmc_table(conn, cells, min_lmc):
    """per cell: synapses from each labeled LMC type (ME + LA inputs)"""
    c = conn[(conn.dir == "in") & conn.reg.isin(["ME", "LA"]) & conn.group.isin(LS) & conn.cell.isin(cells)]
    T = c.pivot_table(index="cell", columns="group", values="w", aggfunc="sum", fill_value=0).reindex(columns=LS, fill_value=0)
    return T[T.sum(axis=1) >= min_lmc]


def main():
    run = sys.argv[1]
    d = run_dir(run)
    H = pd.read_csv(os.path.join(d, "hop2_types.tsv"), sep="\t")
    H = H[H.set == "cand"]
    Ff = pd.read_parquet(os.path.join(d, "feat_fly.parquet"))
    Ff = Ff[Ff.view == "full"]
    print("1. called types in Aedes (cells with >= 10 synapses onto T4/T5) next to the fly's types")
    rows = []
    for t in KEY + ["other", "unclear", "wide-field (CT1-like)"]:
        g, f = H[H.type == t], Ff[Ff.label == t]
        if not len(g) and not len(f):
            continue
        rows.append(dict(type=t, aedes_cells=len(g), syn_onto_T45=int(g.n_t45.sum()),
                         with_ME=f"{(g.part.isin(['ME+LO', 'ME only'])).mean():.0%}" if len(g) else "",
                         with_LO=f"{(g.part.isin(['ME+LO', 'LO only'])).mean():.0%}" if len(g) else "",
                         s_T4=g.s_T4.median(), s_T4_fly=f.s_T4.median(), s_T5=g.s_T5.median(), s_T5_fly=f.s_T5.median(),
                         ME_depth=g.mo_ME.median(), ME_depth_fly=f.mo_ME.median(), p_median=g.p.median()))
    R1 = pd.DataFrame(rows)
    print(R1.round(2).to_string(index=False))
    tot = H.n_t45.sum()
    named = H[H.type.isin(KEY)].n_t45.sum()
    print(f"   synapses onto T4/T5 from these candidates: {int(tot)}; from cells with a fly type name: {named / tot:.0%}; "
          f"wide-field: {H[H.type.str.startswith('wide')].n_t45.sum() / tot:.0%}; unclear: {H[H.type == 'unclear'].n_t45.sum() / tot:.0%}")
    print("\n2. lamina inputs by called type (the classifier did not see these)")
    fl = FT.load_fly()
    Lf = lmc_table(fl["conn"], set(fl["cells"].id), 20)
    lab = dict(zip(fl["cells"].id, fl["cells"].label))
    ae = FT.load_aedes(run)
    La = lmc_table(ae["conn"], set(H.cell), MIN_LMC)
    typ = dict(zip(H.cell, H.type))
    rows = []
    for t in KEY:
        for sp, L, m in (("fly", Lf, lab), ("Aedes", La, typ)):
            g = L[[m.get(c) == t for c in L.index]]
            if len(g) < 3:
                continue
            sh = g.div(g.sum(axis=1), axis=0)
            top = sh.idxmax(axis=1).value_counts()
            rows.append(dict(type=t, species=sp, cells=len(g), **{k: sh[k].mean() for k in LS},
                             top_source=f"{top.index[0]} in {top.iloc[0] / len(g):.0%}"))
    R2 = pd.DataFrame(rows)
    print(R2.round(2).to_string(index=False))
    R1.to_csv(os.path.join(d, "hop2_check_types.tsv"), sep="\t", index=False)
    R2.to_csv(os.path.join(d, "hop2_check_lamina.tsv"), sep="\t", index=False)
    # agreement score: per type present in both, is the Aedes top lamina source the fly's?
    agree = []
    for t in KEY:
        f, a = R2[(R2.type == t) & (R2.species == "fly")], R2[(R2.type == t) & (R2.species == "Aedes")]
        if len(f) and len(a):
            ft = max(LS, key=lambda k: float(f[k].iloc[0]))
            at = max(LS, key=lambda k: float(a[k].iloc[0]))
            agree.append((t, ft, at, int(a.cells.iloc[0])))
    print("\n   main lamina source, fly vs Aedes: " + "; ".join(f"{t}: {ft} vs {at}{'' if ft == at else ' (differs)'} (n {n})"
                                                                for t, ft, at, n in agree))


if __name__ == "__main__":
    main()
