"""Which T4 / T5 input groups feed the short T cells and the middle-layer T-wired cells? The motion run's shape groups
of T4 / T5 input candidates (clusters.tsv, c01..): for each group, how many cells, whether its output goes onto T4
dendrites (in the medulla: ON side) or T5 dendrites (in the lobula: OFF side), and what share of the input of the two
T-wired sets it supplies. Fly, for comparison: T2 = Tm2 12% + Tm3 7% + Mi1 3.5%; T2a = Mi1 17% + Tm1 14%; T3 = Mi1
22% + Tm1 17% + Tm3 8% + Tm4 7% (Mi1, Tm3 feed T4; Tm1, Tm2, Tm4, Tm9 feed T5). No network.
Usage: t_cells_input_groups.py RUN SCAN.parquet"""
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t2t3_search as TS  # noqa: E402
from common import run_dir  # noqa: E402
from faab import ol_meshes  # noqa: E402
from faab.config import TMP  # noqa: E402

run, scan = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(TMP, "t_cells_layers.tsv"), sep="\t", dtype={"root": str})
R = pd.read_parquet(scan).set_index("root")
S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
LABS = list(ol_meshes.FINE)
me, lo = LABS.index("ME_R"), LABS.index("LO_R")
t45 = set(R.index[R.t4t5_R])
K = pd.read_csv(os.path.join(run_dir(run), "clusters.tsv"), sep="\t")
K["new"] = K.cell.map(TS.carry(run, S))
K = K[K.new.notna()]
clu = dict(zip(K.new.astype("int64"), K.cluster))
O = S[S.pre_root.isin(set(clu))].assign(c=lambda x: x.pre_root.map(clu))
tot = O.groupby("c").size()
rows = pd.DataFrame({"cells": pd.Series(clu).value_counts(), "outputs": tot,
                     "onto_T4_dendrites": O[O.post_root.isin(t45) & (O.roi == me)].groupby("c").size() / tot,
                     "onto_T5_dendrites": O[O.post_root.isin(t45) & (O.roi == lo)].groupby("c").size() / tot,
                     "out_in_medulla": O[O.roi == me].groupby("c").size() / tot, "out_in_lobula": O[O.roi == lo].groupby("c").size() / tot}).fillna(0)
sets = {"short": set(P[P.set == "T-wired, proximal inputs (T3-like)"].root.astype("int64")),
        "middle": set(P[P.set == "T-wired, middle-layer inputs"].root.astype("int64")),
        "Tm-side": set(P[P.set == "Tm-side soma"].root.astype("int64"))}
for name, ids in sets.items():
    I = S[S.post_root.isin(ids)]
    rows[f"share_of_{name}_input"] = I[I.pre_root.isin(set(clu))].assign(c=lambda x: x.pre_root.map(clu)).groupby("c").size() / len(I)
    # and the other way: how much of the group's output goes onto this set
    rows[f"output_onto_{name}"] = O[O.post_root.isin(ids)].groupby("c").size() / tot
pd.set_option("display.width", 250)
print(rows.fillna(0).round(3).sort_index().to_string())
print("\nshare of all input from any T4 / T5 input group: " + ", ".join(f"{k} {rows[f'share_of_{k}_input'].sum():.2f}" for k in sets))
