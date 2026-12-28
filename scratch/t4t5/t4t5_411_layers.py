"""Which lobula-plate layer do David's 411 original T4/T5 candidates end in (those whose root in the list is still a
census root today, so only a sample)? Layer by depth below the a-layer: a < 1.5 um, b 1.5-6, deep > 6 (the two
troughs of the census histogram). Also: the whole census, and the census cells within 3 / 5 / 8 columns of the home
column, by the same cuts. No network. Usage: t4t5_411_layers.py DEPTH.tsv SURVEY.tsv BOOK.xlsx"""
import re
import sys

import numpy as np
import openpyxl
import pandas as pd

D = pd.read_csv(sys.argv[1], sep="\t", dtype={"root": str}).set_index("root")
S = pd.read_csv(sys.argv[2], sep="\t", dtype=str)
print("survey columns:", list(S.columns)[:12], "rows", len(S))
ids = set()
for c in S.columns:
    v = S[c].dropna().astype(str)
    if v.str.fullmatch(r"\d{18}").mean() > 0.9:
        ids |= set(v)
        print(f"  id column {c}: {v.nunique()} ids")
layer = lambda x: np.where(x < 1.5, "a (0 um)", np.where(x < 6, "b (3.5 um)", "deep (c / d)"))  # noqa: E731


def show(label, roots):
    s = D.below.reindex(list(roots)).dropna()
    vc = pd.Series(layer(s.to_numpy())).value_counts().reindex(["a (0 um)", "b (3.5 um)", "deep (c / d)"]).fillna(0).astype(int)
    print(f"{label}: {len(s)} with a depth: " + ", ".join(f"{k} {v} ({v / max(len(s), 1):.0%})" for k, v in vc.items()))


show("the 411 candidates still under the same root", ids & set(D.index))
show("whole census", D.index)
wb = openpyxl.load_workbook(sys.argv[3])
ID = re.compile(r"\d{18}")
head, dist, typ = None, {}, {}
for row in wb["T4T5s"].iter_rows(values_only=True):
    v = ["" if x is None else str(x).strip() for x in row]
    if "root_id_curr" in v and head is None:
        head = {h: i for i, h in enumerate(v) if h}
        dcol = next(i for h, i in head.items() if h.startswith("distance from PR group 1"))
    elif head and ID.fullmatch(v[head["root_id_orig"]] or ""):
        r = v[head["root_id_curr"]] or v[head["root_id_orig"]]
        typ[r] = v[head["putative_type"]]
        try:
            dist[r] = float(v[dcol])
        except (ValueError, IndexError):
            pass
for lim in (3, 5, 8):
    for t in ("T4", "T5"):
        show(f"census {t} within {lim} columns of the home column", [r for r, x in dist.items() if x <= lim and typ.get(r) == t])
