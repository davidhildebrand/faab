"""T2 / T3-like cells that share input cells with the PR group 1 target T4 / T5 cells (David 2026-12-08: "Provide
T2/T3 examples that are likely connected to the same Mi/Tm inputs as the target T4/T5 cells").
Network-free: the neuropil scan's synapse table (scratch/t4t5/ol_roi_scan.py), t2t3_search.tsv, the run's shape
clusters carried to the scan's checkpoint, and the targets of a home-column lines JSON.
Input cells of the targets = cells with >= MIN_T synapses onto a target (the T4T5-1 rule), not T4/T5 candidates
themselves and not wide-field (<= WIDE outputs): the columnar Mi / Tm-like inputs. A T-like cell shares an input
cell when that cell gives it >= MIN_Q synapses. Ranked by the number of shared input cells, then synapses.
Writes figures/motion/<run>/t2t3_shared_inputs.tsv and a link spec. Usage:
python -u t2t3_shared_inputs.py RUN SCAN.parquet LINES.json OUT_SPEC.json"""
import json
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t2t3_search as TS  # noqa: E402
from common import run_dir  # noqa: E402

MIN_T, MIN_Q, WIDE = 3, 2, 6000
KINDS = {"proximal only (T3-like)": "T3-like", "mostly proximal (T2a-like)": "T2a-like",
         "distal + proximal (T2- or Tm-like)": "T2-like"}


def main():
    run, scan, lines, out_spec = sys.argv[1:5]
    d = run_dir(run)
    R = pd.read_parquet(scan).set_index("root")
    S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
    P = pd.read_csv(os.path.join(d, "t2t3_search.tsv"), sep="\t").set_index("root")
    P = P[P.kind.isin(KINDS)]
    P = P[(P.kind != "distal + proximal (T2- or Tm-like)") | (P.soma.str.startswith("proximal") & (P.out_t45 < 0.02))]
    P["what"] = P.kind.map(KINDS)
    new = TS.carry(run, S)
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
    clu = {int(new[c]): k for c, k in zip(K.cell, K.cluster) if c in new}
    T = [int(x) for x in json.load(open(lines))["targets"]]
    miss = [t for t in T if t not in R.index]
    print(f"{len(T)} targets; not at this checkpoint: {miss}")
    T = [t for t in T if t in R.index]
    ttype = {t: ("T4" if R.in_ME_R[t] >= R.in_LO_R[t] else "T5") for t in T}
    t45 = set(R.index[R.t4t5_R])
    e = S[S.post_root.isin(T) & (S.pre_root != S.post_root)].groupby(["pre_root", "post_root"]).size().rename("n").reset_index()
    e = e[(e.n >= MIN_T) & ~e.pre_root.isin(t45)]
    e = e[R.n_out.reindex(e.pre_root).to_numpy() <= WIDE]
    U = sorted(set(e.pre_root))
    feeds = e.groupby("pre_root").post_root.apply(list).to_dict()
    print(f"input cells of the targets (>= {MIN_T} synapses onto one, columnar size, not T4/T5): {len(U)}; by shape cluster "
          f"{pd.Series([clu.get(u, '(none)') for u in U]).value_counts().to_dict()}")
    q = S[S.pre_root.isin(U) & S.post_root.isin(P.index)].groupby(["pre_root", "post_root"]).size().rename("n").reset_index()
    q = q[q.n >= MIN_Q]
    rows = []
    for cell, g in q.groupby("post_root"):
        tg = sorted({t for u in g.pre_root for t in feeds[u]})
        rows.append(dict(cell=cell, what=P.what[cell], soma=P.soma[cell], n_in=int(P.n_in[cell]), shared_cells=len(g),
                         shared_syn=int(g.n.sum()), share_of_inputs=g.n.sum() / P.n_in[cell],
                         shared_mi1_like=int(sum(clu.get(u) in ("c01", "c09") for u in g.pre_root)),
                         clusters="; ".join(f"{k} {v}" for k, v in pd.Series([clu.get(u, "(none)") for u in g.pre_root]).value_counts().items()),
                         targets_T4=sum(ttype[t] == "T4" for t in tg), targets_T5=sum(ttype[t] == "T5" for t in tg),
                         targets="; ".join(str(t) for t in tg), inputs="; ".join(f"{u}:{n}" for u, n in zip(g.pre_root, g.n))))
    Q = pd.DataFrame(rows).sort_values(["shared_cells", "shared_syn"], ascending=False)
    Q.to_csv(os.path.join(d, "t2t3_shared_inputs.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(f"\nT-like cells sharing >= 1 input cell with a target: {len(Q)} ({Q.what.value_counts().to_dict()}); "
          f">= 3 shared input cells: {(Q.shared_cells >= 3).sum()}")
    for w in ("T3-like", "T2a-like", "T2-like"):
        print(f"\n{w}: top by shared input cells")
        print(Q[Q.what == w].head(10)[["cell", "soma", "n_in", "shared_cells", "shared_syn", "share_of_inputs", "shared_mi1_like",
                                       "clusters", "targets_T4", "targets_T5"]].round(2).to_string(index=False))
    ok = Q[(Q.n_in <= 600) & ~Q.soma.str.startswith("distal") & (Q.shared_cells >= 3)]  # examples: columnar size, soma not Tm-like
    pick = {w: ok[ok.what == w].head(n).cell.tolist() for w, n in (("T3-like", 6), ("T2a-like", 3), ("T2-like", 2))}
    chosen = [c for v in pick.values() for c in v]
    used = sorted({int(x.split(":")[0]) for s in Q[Q.cell.isin(chosen)].inputs for x in s.split("; ")})
    tg = sorted({int(t) for s in Q[Q.cell.isin(chosen)].targets for t in s.split("; ")})
    print(f"\nexamples: {pick}\nshared input cells of the examples: {len(used)}; targets they feed: {len(tg)}")
    for c in chosen:
        r = Q[Q.cell == c].iloc[0]
        print(f"  {c} ({r.what}, soma {r.soma}): shares {r.shared_cells} input cells ({r.shared_syn} synapses, {r.share_of_inputs:.0%} of its "
              f"inputs; {r.clusters}) with targets {r.targets}\n      inputs {r.inputs}")
    mi = [u for u in used if clu.get(u) in ("c01", "c09")]
    tm = [u for u in used if u not in mi]
    neurons = [{"name": "T3-like cells sharing inputs with the targets", "color": "#E69F00", "ids": [str(x) for x in pick["T3-like"]]}]
    if pick["T2a-like"]:
        neurons.append({"name": "T2a-like cells sharing inputs with the targets", "color": "#CC79A7", "ids": [str(x) for x in pick["T2a-like"]]})
    if pick["T2-like"]:
        neurons.append({"name": "T2-like candidates sharing inputs with the targets", "color": "#56B4E9", "ids": [str(x) for x in pick["T2-like"]]})
    neurons += [{"name": "shared input cells, Mi1-like", "color": "#009E73", "ids": [str(x) for x in mi]},
                {"name": "shared input cells, other Mi / Tm-like", "color": "#0072B2", "ids": [str(x) for x in tm]},
                {"name": "target T4 cells (PR group 1)", "color": "#F0E442", "ids": [str(t) for t in tg if ttype[t] == "T4"]},
                {"name": "target T5 cells (PR group 1)", "color": "#D55E00", "ids": [str(t) for t in tg if ttype[t] == "T5"]}]
    neurons = [n for n in neurons if n["ids"]]
    spec = {"neurons": neurons, "meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"]}], "layout": "xy-3d", "image": True,
            "position": [7340, 18240, 4370], "scale": 9000, "compact": True, "select": neurons[0]["name"],
            "out": out_spec.replace("_spec.json", "_ng.txt")}
    json.dump(spec, open(out_spec, "w"), indent=1)
    print("spec", out_spec)


if __name__ == "__main__":
    main()
