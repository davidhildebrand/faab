"""T4/T5 -> X -> descending neuron convergence with ALL T4/T5 candidates (David 2026-12-08: "Let's run the convergence
test again with all T4/T5 candidates"; the 2026-10-24 search had ~143 labeled T4/T5, about a tenth of them).
Network-free: the per-cell neuropil scan (ol_roi_scan.py: T4/T5 rule per side, synapse -> neuropil) + the local
synapse snapshot pinned to the scan's checkpoint + a SeaTable copy (labels; descending neurons) + the nuclei table.

Fly yardstick (optic-lobe:v1.1, fly_type_profile.py): an LPLC2 cell gets 38% of its ~2,200 inputs from T4 + T5
(all four lobula plate layers alike), LLPC1 41%, LPC1 54%, LPLC1 16%; 91 / 142 / 109 / 66 cells per side.

X cells = every cell that is not itself a T4/T5 candidate, pooled over ALL its T4/T5 inputs (no per-edge floor):
n_src distinct T4/T5 cells, synapses, share of the cell's inputs. 'T4/T5-driven' = share >= SHARE and n_src >= NSRC.
Each X gets its neuropil profile and the share of its outputs outside the eight optic-lobe neuropils ('leaves the
optic lobe' >= LEAVES). X -> descending neurons: every synapse (pooled per DN over the X cells).
Writes figures/t4t5/<stamp>_convergence_X.tsv, _DN.tsv, _groups.tsv.
Usage: python -u t4t5_convergence.py SCAN.parquet SEATABLE.tsv [NUCLEI.tsv]"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from faab import ol_meshes, synsnap
from faab.config import FIGURES
from faab.partners.sheet import utc_stamp

SHARE, NSRC, LEAVES = 0.10, 20, 0.30
LABS = list(ol_meshes.FINE)


def main():
    stamp = utc_stamp()
    R = pd.read_parquet(sys.argv[1]).set_index("root")
    tag = R.checkpoint.iloc[0]
    S = pq.read_table(sys.argv[1].replace(".parquet", "_syn.parquet")).to_pandas()
    st = pd.read_csv(sys.argv[2], sep="\t", dtype=str).fillna("")
    st = st[st.root_now.str.match(r"^\d{18}$")]
    st["root"] = st.root_now.astype("int64")
    st["label"] = st[["superclass", "class", "subclass", "subsubclass", "type"]].apply(
        lambda r: " / ".join(x.strip() for x in r if x.strip()), axis=1)
    lab = st.drop_duplicates("root").set_index("root")
    vol = {}
    if len(sys.argv) > 3:
        nu = pd.read_csv(sys.argv[3], sep="\t")
        vol = dict(zip(nu.id.astype(str), nu.volume))
    dn = lab[lab.superclass.str.strip() == "descending_neuron"]
    print(f"checkpoint {tag}; SeaTable descending neurons {len(dn)} cells")
    fine_out = R[[f"out_{L}" for L in LABS]].sum(axis=1)
    R["out_outside"] = (R.n_out - fine_out) / R.n_out.clip(lower=1)
    src = {s: set(R.index[R[f"t4t5_{s}"]]) for s in "RL"}
    allsrc = src["R"] | src["L"]
    snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
    Xall, groups_rows = [], []
    for s in "RL":
        lop = LABS.index(f"LOP_{s}")
        e = S[S.pre_root.isin(src[s]) & ~S.post_root.isin(allsrc)]
        g = e.groupby("post_root")
        X = pd.DataFrame({"n_src": g.pre_root.nunique(), "syn": g.size(), "syn_lop": g.roi.apply(lambda v: int((v == lop).sum()))})
        X = X.join(R[["n_in", "n_out", "out_outside"] + [f"in_{L}_{s}" for L in ("ME", "LO", "LOP")]], how="left")
        X["share"] = X.syn / X.n_in.clip(lower=1)
        for L in ("ME", "LO", "LOP"):
            X[f"in_{L}"] = X.pop(f"in_{L}_{s}") / X.n_in.clip(lower=1)
        X["side"] = s
        X["label"] = [lab.label.get(r, "") for r in X.index]
        X["status"] = [lab.status.get(r, "") for r in X.index]
        X["driven"] = (X.share >= SHARE) & (X.n_src >= NSRC)
        X["leaves"] = (X.out_outside >= LEAVES) & (X.n_out >= 50)
        t = len(src[s])
        print(f"\n=========== side {s}: {t:,} T4/T5 candidates, {len(e):,} output synapses onto {len(X):,} other cells")
        print(f"  X cells by number of distinct T4/T5 inputs: >= 10: {(X.n_src >= 10).sum():,}; >= 20: {(X.n_src >= 20).sum():,}; "
              f">= 50: {(X.n_src >= 50).sum():,}; >= 100: {(X.n_src >= 100).sum():,}")
        D = X[X.driven]
        print(f"  T4/T5-driven (>= {SHARE:.0%} of inputs from >= {NSRC} T4/T5): {len(D):,} cells; of them leaving the optic lobe "
              f"(>= {LEAVES:.0%} of outputs outside its neuropils): {int(D.leaves.sum()):,}")
        bins = [0, 300, 1000, 3000, 10000, 10 ** 9]
        names = ["< 300", "300-1k", "1k-3k", "3k-10k", ">= 10k"]
        D = D.assign(size=pd.cut(D.n_in, bins, labels=names, right=False),
                     kind=np.where(D.leaves, "leaves OL", "stays in OL"),
                     lo=np.where(D.in_LO >= 0.2, "LO + LOP input", "LOP input only"))
        print("  T4/T5-driven cells by inputs per cell x kind x input neuropils:")
        print("    " + D.groupby(["kind", "lo", "size"], observed=True).size().unstack(fill_value=0).to_string().replace("\n", "\n    "))
        print("  SeaTable labels of the T4/T5-driven cells:", D.label.replace("", "(not in SeaTable)").value_counts().head(12).to_dict())
        # X -> DN: all output synapses of the X cells with >= 10 T4/T5 inputs
        V = X[X.n_src >= 10]
        o = snap.synapses(pre=V.index.to_numpy(), when=tag)
        o = o[o.pre_root != o.post_root]
        od = o[o.post_root.isin(set(dn.index))]
        ed = od.groupby(["pre_root", "post_root"]).size().rename("n").reset_index()
        X["dn_syn"] = ed.groupby("pre_root").n.sum().reindex(X.index).fillna(0).astype(int)
        X["dn_n"] = ed[ed.n >= 3].groupby("pre_root").post_root.nunique().reindex(X.index).fillna(0).astype(int)
        top = ed.sort_values("n", ascending=False).groupby("pre_root").head(3)
        X["dn_top"] = top.groupby("pre_root").apply(lambda q: "; ".join(f"{p}:{n}" for p, n in zip(q.post_root, q.n))).reindex(X.index).fillna("")
        # per DN, pooled over the X cells
        dn_in = snap.synapses(post=sorted(set(ed.post_root)), when=tag)
        dn_tot = dn_in[dn_in.pre_root != dn_in.post_root].groupby("post_root").size()
        ed = ed.assign(driven=ed.pre_root.map(X.driven), xshare=ed.pre_root.map(X.share), xsrc=ed.pre_root.map(X.n_src))
        ed["w_t45"] = ed.n * ed.xshare  # synapses weighted by the X cell's T4/T5 input share: disynaptic T4/T5 drive
        Dn = ed.groupby("post_root").agg(n_x=("pre_root", "nunique"), syn=("n", "sum"), w_t45=("w_t45", "sum"),
                                         n_x_driven=("driven", "sum"), syn_driven=("n", lambda v: int(v[ed.loc[v.index, "driven"]].sum())))
        Dn["n_in"] = dn_tot.reindex(Dn.index)
        Dn["share_x"] = Dn.syn / Dn.n_in
        Dn["share_driven"] = Dn.syn_driven / Dn.n_in
        Dn["t45_equiv_share"] = Dn.w_t45 / Dn.n_in
        Dn["label"] = [dn.label.get(r, "") for r in Dn.index]
        Dn["dn_side"] = [dn.side.get(r, "") for r in Dn.index]
        Dn["nucleus_volume"] = [vol.get(str(dn.nucleus_id.get(r, "")).split(".")[0], np.nan) for r in Dn.index]
        Dn["x_side"] = s
        Dn = Dn.sort_values("w_t45", ascending=False)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 60)
        print(f"\n  descending neurons by disynaptic T4/T5 drive (X synapses weighted by each X cell's T4/T5 share), side {s} X cells:")
        print("    " + Dn.head(15)[["label", "dn_side", "n_in", "n_x", "syn", "share_x", "n_x_driven", "syn_driven", "share_driven",
                                    "t45_equiv_share", "nucleus_volume"]].round(3).to_string().replace("\n", "\n    "))
        print(f"  DNs with >= 5% of their input from T4/T5-driven cells: {(Dn.share_driven >= 0.05).sum()}; >= 10%: {(Dn.share_driven >= 0.10).sum()}")
        hit = Dn[Dn.label.str.contains("DNp01")]
        print("  DNp01-labeled cells reached:" + ("\n    " + hit[["label", "dn_side", "n_in", "n_x", "syn", "share_x", "syn_driven"]].to_string().replace("\n", "\n    ") if len(hit) else " none"))
        # populations: T4/T5-driven cells that leave the optic lobe, grouped by shared DN targets (>= 3 synapses each)
        P = X[X.driven & X.leaves]
        tg = {x: set(ed[(ed.pre_root == x) & (ed.n >= 3)].post_root) for x in P.index}
        xs = [x for x in P.index if tg[x]]
        parent = {x: x for x in xs}

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for i, a in enumerate(xs):
            for b in xs[i + 1:]:
                if len(tg[a] & tg[b]) / len(tg[a] | tg[b]) >= 0.5:
                    parent[find(a)] = find(b)
        G = defaultdict(list)
        for x in xs:
            G[find(x)].append(x)
        print(f"\n  T4/T5-driven cells leaving the optic lobe: {len(P)}; with a >= 3-synapse DN target: {len(xs)}; "
              f"groups sharing >= half of their DN targets, largest first: {sorted((len(v) for v in G.values()), reverse=True)[:12]}")
        for k, mem in enumerate(sorted(G.values(), key=len, reverse=True)[:6]):
            q = P.loc[mem]
            shared = set.intersection(*(tg[x] for x in mem))
            print(f"    group {k + 1}: {len(mem)} cells; inputs per cell median {q.n_in.median():.0f} ({q.n_in.min()}-{q.n_in.max()}); "
                  f"T4/T5 share median {q.share.median():.2f}; LO share {q.in_LO.median():.2f}, LOP {q.in_LOP.median():.2f}; labels "
                  f"{q.label.replace('', '(not in SeaTable)').value_counts().head(3).to_dict()}; shared DNs "
                  f"{[(int(t), dn.label.get(t, '')) for t in list(shared)[:3]]}")
            print(f"       members: {[int(x) for x in mem[:8]]}{' ...' if len(mem) > 8 else ''}")
            groups_rows += [dict(side=s, group=k + 1, cell=int(x)) for x in mem]
        # the LPLC2-like profile, whatever the DN targets: driven, leaves, LO and LOP input, columnar size
        Lp = P[(P.in_LO >= 0.2) & (P.in_LOP >= 0.2) & (P.n_in.between(300, 10000))]
        print(f"\n  LPLC-like profile (T4/T5-driven, leaves the optic lobe, >= 20% of inputs in LO and in LOP, 300-10,000 inputs): {len(Lp)} cells")
        if len(Lp):
            print("    " + Lp.sort_values("share", ascending=False).head(25)[["n_src", "syn", "n_in", "n_out", "share", "in_LO", "in_LOP",
                                                                              "out_outside", "dn_syn", "dn_top", "label"]].round(2).to_string().replace("\n", "\n    "))
        Lc = P[(P.in_LO < 0.2) & (P.n_in.between(300, 10000))]
        print(f"  LPC-like profile (same, inputs in LOP only): {len(Lc)} cells")
        if len(Lc):
            print("    " + Lc.sort_values("share", ascending=False).head(15)[["n_src", "syn", "n_in", "n_out", "share", "in_LO", "in_LOP",
                                                                              "out_outside", "dn_syn", "dn_top", "label"]].round(2).to_string().replace("\n", "\n    "))
        Xall.append(X)
        Dn.to_csv(os.path.join(FIGURES, "t4t5", f"{stamp}_convergence_DN_{s}.tsv"), sep="\t")
    Xall = pd.concat(Xall)
    Xall[Xall.n_src >= 10].to_csv(os.path.join(FIGURES, "t4t5", f"{stamp}_convergence_X.tsv"), sep="\t")
    pd.DataFrame(groups_rows).to_csv(os.path.join(FIGURES, "t4t5", f"{stamp}_convergence_groups.tsv"), sep="\t", index=False)
    print(f"\nwritten figures/t4t5/{stamp}_convergence_X.tsv, _DN_R.tsv, _DN_L.tsv, _groups.tsv")


if __name__ == "__main__":
    main()
