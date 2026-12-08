"""Fly reference profile of cell types from neuPrint optic-lobe:v1.1 (one male optic lobe, right side; serial queries,
cached in figures/motion/fly/profile_<type>_*.tsv). David 2026-12-08: "Are there cell types in FAAB that resemble
Drosophila T2 or T3 cells?" and "Can we say anything more now about putative Mi1-like cells?"
Per type: number of cells, synapses per cell, where its inputs and outputs lie (neuropil, and medulla / lobula /
lobula plate layer from the roiInfo layer ROIs), its input and output partner types with shares, and how much of that
is with T4 / T5.
Usage: fly_type_profile.py T2 T2a T3 Mi1 ..."""
import json
import os
import re
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402

OUT = run_dir("fly")
PAUSE = 0.5


def nc():
    from faab.clients.neuprint import OPTIC_LOBE, client
    return client(OPTIC_LOBE)


_c = None


def q(cy):
    global _c
    _c = _c or nc()
    time.sleep(PAUSE)
    return _c.fetch_custom(cy)


def cached(name, cy):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return pd.read_csv(p, sep="\t")
    d = q(cy)
    d.to_csv(p, sep="\t", index=False)
    return d


def profile(t):
    cells = cached(f"profile_{t}_cells.tsv", f"MATCH (n:Neuron) WHERE n.type = '{t}' "
                   "RETURN n.bodyId AS id, n.pre AS pre, n.post AS post, n.roiInfo AS roi")
    ins = cached(f"profile_{t}_in.tsv", f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE b.type = '{t}' "
                 "RETURN a.type AS type, sum(e.weight) AS w, count(DISTINCT a) AS cells, e.roiInfo AS roi")
    outs = cached(f"profile_{t}_out.tsv", f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE a.type = '{t}' "
                  "RETURN b.type AS type, sum(e.weight) AS w, count(DISTINCT b) AS cells, e.roiInfo AS roi")
    print(f"\n================ {t}: {len(cells)} cells; per cell median outputs (pre sites) {cells.pre.median():.0f}, "
          f"inputs (post sites) {cells.post.median():.0f}")
    tot = {}
    for r in cells.roi:
        for k, v in json.loads(r).items():
            for kind in ("pre", "post"):
                tot[(k, kind)] = tot.get((k, kind), 0) + v.get(kind, 0)
    R = pd.Series(tot).unstack(fill_value=0)
    for kind, name in (("post", "inputs"), ("pre", "outputs")):
        if kind not in R:
            continue
        top = R.loc[[k for k in R.index if re.fullmatch(r"(ME|LO|LOP|LA|AME)\(R\)", k)], kind]
        n = top.sum() or 1
        print(f"  {name} by neuropil: " + ", ".join(f"{k[:-3]} {100 * v / n:.0f}%" for k, v in top.sort_values(ascending=False).items() if v / n >= 0.01))
        for np_ in ("ME", "LO", "LOP"):
            lay = R.loc[[k for k in R.index if re.fullmatch(rf"{np_}_R_layer_\d+", k)], kind]
            if lay.sum() >= 0.02 * n:
                m = lay.sum()
                print(f"     {np_} layers: " + ", ".join(f"{int(k.split('_')[-1])}: {100 * v / m:.0f}%" for k, v in lay.items() if v / m >= 0.03))
    for name, d in (("inputs from", ins), ("outputs to", outs)):
        g = d.assign(type=d.type.fillna("(untyped)")).groupby("type").agg(w=("w", "sum"), cells=("cells", "sum")).sort_values("w", ascending=False)
        n = g.w.sum()
        print(f"  {name} ({n:,} synapses): " + ", ".join(f"{k} {100 * v / n:.1f}%" for k, v in g.w.head(14).items()))
        t45 = g[g.index.str.match(r"T[45][a-d]$")].w.sum()
        print(f"     of that T4 {100 * g[g.index.str.match(r'T4[a-d]$')].w.sum() / n:.1f}%, "
              f"T5 {100 * g[g.index.str.match(r'T5[a-d]$')].w.sum() / n:.1f}% (T4 + T5 {t45:,} synapses)")
    return cells, ins, outs


if __name__ == "__main__":
    for t in sys.argv[1:]:
        profile(t)
