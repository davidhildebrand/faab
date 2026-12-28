"""Fly reference (neuPrint optic-lobe:v1.1, serial queries, cached): which connectivity and layer features tell T2 /
T2a / T3 from Tm cells? Per cell: where its inputs and outputs lie (medulla layers 1-10, lobula layers, from the
roiInfo layer ROIs) and whom it talks to, grouped into classes that can also be recognized in Aedes (lamina cells
L1-L5, Mi1, T4 / T5, cells that leave the optic lobe, ...). Then, per feature, how well it separates each T type
from the pooled Tm cells (AUC; 0.5 = useless, 1 = perfect), and a small combined model.
Usage: fly_t2_tm_features.py  -> figures/motion/fly/t2_tm_features.tsv"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402

OUT = run_dir("fly")
_c = None


def q(cy):
    global _c
    if _c is None:
        from faab.clients.neuprint import OPTIC_LOBE, client
        _c = client(OPTIC_LOBE)
    time.sleep(0.5)
    return _c.fetch_custom(cy)


def cached(name, cy):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return pd.read_csv(p, sep="\t")
    d = q(cy)
    d.to_csv(p, sep="\t", index=False)
    return d


def safe(t):
    return re.sub(r"[^A-Za-z0-9]", "_", t)


# every fly type with cells in the right medulla AND lobula (not only Tm: MeLo and others also have a cell body on
# the distal side and could pass for a T cell by their arbor); types with < 20 cells in the Aedes-style pool are
# dropped below, before their partner tables are asked for
T = cached("t2_tm_types_wide.tsv", "MATCH (n:Neuron) WHERE n.`ME(R)` AND n.`LO(R)` AND n.pre >= 30 AND n.post >= 60 AND n.type IS NOT NULL "
           "RETURN n.type AS type, count(n) AS n")
types = sorted(T[(T.n >= 20) & ~T.type.str.match(r"T[45][a-d]$")].type)
print(f"types with >= 20 cells in the medulla and lobula: {len(types)}")
MINPOOL = 20
VPN = re.compile(r"^(LC|LPLC|LT|LLPC|LPC|MeTu|MeVP|MeLo.*VP|aMe)")


def group(t, way):
    if not isinstance(t, str):
        return "untyped"
    if re.fullmatch(r"L[1-5]", t):
        return t
    if t in ("R7", "R8", "R7p", "R7y", "R8p", "R8y", "R7d", "R8d"):
        return "R7R8"
    if t == "Mi1":
        return "Mi1"
    if re.fullmatch(r"T4[a-d]", t):
        return "T4"
    if re.fullmatch(r"T5[a-d]", t):
        return "T5"
    if t in ("C2", "C3"):
        return "C2C3"
    if t in ("T2", "T2a", "T3"):
        return "T2T3"
    if re.match(r"Tm[0-9]", t):
        return "Tm"
    if re.match(r"TmY", t):
        return "TmY"
    if re.match(r"Mi", t):
        return "Mi_other"
    if re.match(r"Dm", t):
        return "Dm"
    if re.match(r"Pm", t):
        return "Pm"
    if re.match(r"Li", t):
        return "Li"
    if VPN.match(t):
        return "VPN"
    return "other"


rows = []
for t in types:
    cells = cached(f"profile_{safe(t)}_cells.tsv", f"MATCH (n:Neuron) WHERE n.type = '{t}' RETURN n.bodyId AS id, n.pre AS pre, n.post AS post, n.roiInfo AS roi")
    inpool = 0
    for x in cells.itertuples():
        R = json.loads(x.roi)
        g = lambda k, s: R.get(k, {}).get(s, 0)  # noqa: E731
        inpool += (x.post >= 60 and g("ME(R)", "post") / max(x.post, 1) >= 0.4 and g("LO(R)", "pre") / max(x.pre, 1) >= 0.2
                   and g("LOP(R)", "pre") / max(x.pre, 1) < 0.05 and g("LOP(R)", "post") / max(x.post, 1) < 0.05)
    if inpool < MINPOOL:
        continue
    ins = cached(f"percell_{safe(t)}_in.tsv", f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE b.type = '{t}' RETURN b.bodyId AS id, a.type AS ptype, sum(e.weight) AS w")
    outs = cached(f"percell_{safe(t)}_out.tsv", f"MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE a.type = '{t}' RETURN a.bodyId AS id, b.type AS ptype, sum(e.weight) AS w")
    gi = ins.assign(g=ins.ptype.map(lambda x: group(x, "in"))).groupby(["id", "g"]).w.sum().unstack(fill_value=0)
    go = outs.assign(g=outs.ptype.map(lambda x: group(x, "out"))).groupby(["id", "g"]).w.sum().unstack(fill_value=0)
    gi = gi.div(gi.sum(axis=1).clip(lower=1), axis=0).add_prefix("in_from_")
    go = go.div(go.sum(axis=1).clip(lower=1), axis=0).add_prefix("out_to_")
    for x in cells.itertuples():
        R = json.loads(x.roi)
        f = dict(id=x.id, type=t, n_out=x.pre, n_in=x.post)
        pre = lambda k: R.get(k, {}).get("pre", 0)   # noqa: E731
        post = lambda k: R.get(k, {}).get("post", 0)  # noqa: E731
        f["in_ME"], f["in_LO"], f["in_LOP"] = post("ME(R)") / max(x.post, 1), post("LO(R)") / max(x.post, 1), post("LOP(R)") / max(x.post, 1)
        f["out_ME"], f["out_LO"], f["out_LOP"] = pre("ME(R)") / max(x.pre, 1), pre("LO(R)") / max(x.pre, 1), pre("LOP(R)") / max(x.pre, 1)
        mi = np.array([post(f"ME_R_layer_{k:02d}") for k in range(1, 11)], float)
        mo = np.array([pre(f"ME_R_layer_{k:02d}") for k in range(1, 11)], float)
        lo = np.array([pre(f"LO_R_layer_{k}") for k in range(1, 8)], float)
        li = np.array([post(f"LO_R_layer_{k}") for k in range(1, 8)], float)
        for k in range(10):
            f[f"me_in_M{k + 1}"] = mi[k] / max(mi.sum(), 1)
            f[f"me_out_M{k + 1}"] = mo[k] / max(mo.sum(), 1)
        for k in range(7):
            f[f"lo_out_Lo{k + 1}"] = lo[k] / max(lo.sum(), 1)
        f["me_in_distal"], f["me_in_prox"] = mi[:3].sum() / max(mi.sum(), 1), mi[7:].sum() / max(mi.sum(), 1)
        f["me_out_distal"], f["me_out_prox"] = mo[:3].sum() / max(mo.sum(), 1), mo[7:].sum() / max(mo.sum(), 1)
        f["me_out_n"], f["me_in_n"], f["lo_out_n"], f["lo_in_n"] = mo.sum(), mi.sum(), lo.sum(), li.sum()
        f["lo_out_depth"] = float((lo * (np.arange(7) + 0.5) / 7).sum() / max(lo.sum(), 1))
        f["lo_in_per_out"] = li.sum() / max(lo.sum(), 1)
        f["me_out_per_in"] = mo.sum() / max(mi.sum(), 1)
        rows.append(f)
    P = gi.join(go, how="outer").fillna(0)
    for r in rows[-len(cells):]:
        if r["id"] in P.index:
            r.update(P.loc[r["id"]].to_dict())
    print(f"  {t}: {len(cells)} cells, {inpool} in the pool", flush=True)
F = pd.DataFrame(rows).fillna(0)
F["in_from_L"] = F[[c for c in F.columns if re.fullmatch(r"in_from_L[1-5]", c)]].sum(axis=1)
F["out_to_T4T5"] = F.get("out_to_T4", 0) + F.get("out_to_T5", 0)
# the Aedes pool's rules, so the comparison is between cells the Aedes search would also hold
pool = (F.n_in >= 60) & (F.in_ME >= 0.4) & (F.out_LO >= 0.2) & (F.out_LOP < 0.05) & (F.in_LOP < 0.05)
print(f"cells {len(F)}; in the pool (medulla inputs, lobula outputs, no lobula plate) {int(pool.sum())}")
print("  per type in the pool: " + ", ".join(f"{t} {int(n)}" for t, n in F[pool].type.value_counts().items()))
F["pool"] = pool
F.to_csv(os.path.join(OUT, "t2_tm_features.tsv"), sep="\t", index=False)
P = F[pool]
feats = [c for c in F.columns if c not in ("id", "type", "pool")]
tm = P[~P.type.isin(["T2", "T2a", "T3"])]  # every other type in the pool, not only the Tm cells
print("the other types in the pool: " + ", ".join(f"{t} {int(n)}" for t, n in tm.type.value_counts().items()))


def auc(a, b):
    from scipy.stats import mannwhitneyu
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return mannwhitneyu(a, b).statistic / (len(a) * len(b))


pd.set_option("display.width", 250)
for t in ("T2", "T2a", "T3"):
    A = P[P.type == t]
    res = []
    for f in feats:
        u = auc(A[f].to_numpy(float), tm[f].to_numpy(float))
        # the worst single Tm type for this feature: a feature must separate T from EVERY Tm type
        worst, who = min(((abs(auc(A[f].to_numpy(float), g[f].to_numpy(float)) - 0.5), n) for n, g in tm.groupby("type") if len(g) >= MINPOOL),
                         default=(np.nan, ""))
        res.append((f, u, 0.5 + worst, who, A[f].median(), tm[f].median()))
    R = pd.DataFrame(res, columns=["feature", "auc_vs_all_Tm", "auc_vs_hardest_Tm_type", "hardest_type", f"{t}_median", "Tm_median"])
    R["sep"] = (R.auc_vs_all_Tm - 0.5).abs()
    print(f"\n{t} ({len(A)} cells) against Tm ({len(tm)} cells in {tm.type.nunique()} types): the best single features")
    print(R.sort_values("auc_vs_hardest_Tm_type", ascending=False).head(18).drop(columns="sep").round(3).to_string(index=False))
