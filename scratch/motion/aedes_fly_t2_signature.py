"""Do Aedes cells carry the fly T2 signature? Fly T2 against every other medulla -> lobula type: output onto Mi1 (2%
of outputs), input from T5 / T4 (2-3%), lobula outputs in one layer just under the T5 layer, medulla outputs in the
proximal layers. Here: those features by soma side inside each arbor shape, and how many cells of the whole pool
show the wiring part of the signature. Usage: aedes_fly_t2_signature.py"""
import os
import numpy as np
import pandas as pd
from faab.config import REPO, TMP  # noqa: E402,F401

F = pd.read_csv(os.path.join(TMP, "aedes_t_side_score.tsv"), sep="\t", dtype={"root": str})
side = F.soma.map({"proximal side (T-like)": "T side", "distal side (Tm-like)": "Tm side", "no nucleus": "no nucleus"})
F["side"] = side
F["lo_out_spread"] = 0.0
lo = F[[f"lo_out_Lo{k}" for k in range(1, 8)]].to_numpy(float)
F["lo_out_top_layer_share"] = lo.max(axis=1)
cols = ["out_to_Mi1", "in_from_T4T5", "in_from_Mi1", "in_from_L", "me_out_n", "me_out_prox", "me_in_prox", "lo_out_depth", "lo_out_top_layer_share", "out_to_VPN", "out_to_T4T5", "t_side_score"]
pd.set_option("display.width", 250)
print("medians by arbor shape and soma side (fly T2: out_to_Mi1 0.020, in from T4 + T5 0.028, me_out_prox ~0.5, lobula outputs 98% in one layer):")
g = F.groupby(["arbor", "side"])
print(g[cols].median().round(3).assign(cells=g.size()).to_string())
print("\nshare of cells with any output onto Mi1-like cells / any input from T4 / T5 candidates:")
print(pd.DataFrame({"out_to_Mi1 > 0.005": g.out_to_Mi1.apply(lambda v: round(float((v > 0.005).mean()), 2)),
                    "in_from_T4T5 > 0.005": g.in_from_T4T5.apply(lambda v: round(float((v > 0.005).mean()), 2)), "cells": g.size()}).to_string())
sig = (F.out_to_Mi1 >= 0.01) & (F.in_from_T4T5 >= 0.01)
print(f"\ncells with both (>= 1% of outputs onto Mi1-like cells and >= 1% of inputs from T4 / T5 candidates): {int(sig.sum())} of {len(F)}")
print(pd.crosstab(F[sig].arbor, F[sig].side, margins=True).to_string())
S = F[sig]
print("their medians: " + ", ".join(f"{c} {S[c].median():.3f}" for c in cols + ["n_in", "n_out", "out_LO", "out_ME"]))
for name, m in (("output onto Mi1-like >= 1%", F.out_to_Mi1 >= 0.01), ("input from T4 / T5 >= 1%", F.in_from_T4T5 >= 0.01)):
    print(f"\n{name}: {int(m.sum())} cells")
    print(pd.crosstab(F[m].arbor, F[m].side, margins=True).to_string())
