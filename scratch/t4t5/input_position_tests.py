"""What else separates the cells that feed the BASE, the MIDDLE and the TIPS of the T4 / T5 dendrites (David
2026-12-30: "Is there anything else that differentiates the inputs to the T4/T5 base, mid, distal dendrite parts?
Morphology? Connectivity? Any other criteria with which to sub-group them?").

Every input cell with features (input_types.py) gets one position per side (T4 in the medulla, T5 in the lobula): the
median over its dendrite partners (pairs with >= 3 synapses) of where its synapses sit (0 base, 1 tips), and a part:
base < 1/3, middle, tips > 2/3. Then, network-free:
  1. how well each block of measures PREDICTS the position (cross-validated, random forest): shape, depth, contacts
     (the three blocks of the grouping), and a block of measures the grouping did not use
  2. every single measure: median per part and rank correlation with the position
  3. the groups inside each part, with the measures the grouping did not use (independent support for sub-groups)
Measures the grouping did not use: dendrite partners per cell, synapses per partner, how tightly the cell keeps its
position across partners, synapses back from T4 / T5, how selective it is for one a-d subtype, lamina input (share
of its input, and which putative L1-L5 type), photoreceptor input, and wiring among the input cells themselves
(input from / output to the cells of each part).
The fly runs as the control (published types in place of groups).
Usage: input_position_tests.py RUN|fly"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import input_types as IT  # noqa: E402

MIN_PAIRS = 3
PARTS = ["base", "middle", "tips"]
LS = ["L1", "L2", "L3", "L4", "L5"]
SIDE = {"T4": "ME", "T5": "LO"}
SHAPE = ["n_sites", "r_io", "f_LA", "f_ME", "f_LO", "f_LOP", "f_else", "d05", "d50", "d95", "lat_ME", "lat90_ME", "lat_LO", "lat_LOP"]
CONTACTS = ["out_T4_ME", "out_T5_LO", "out_T45_LOP", "in_T45", "t4_share"] + [f"os_{s}" for s in IT.SUB] + [f"is_{s}" for s in IT.SUB]


def part_of(s):
    return pd.cut(s, [-np.inf, 1 / 3, 2 / 3, np.inf], labels=PARTS).astype(str)


def positions(which, R):
    E = IT.pair_positions(which)
    E = E[E.pre.isin(R.index)]
    P = E.groupby(["target", "pre"]).agg(pairs=("s", "size"), s=("s", "median"), q25=("s", lambda v: v.quantile(.25)),
                                         q75=("s", lambda v: v.quantile(.75)), syn=("n", "sum")).reset_index()
    P["syn_per_partner"] = P.syn / P.pairs
    P["spread"] = P.q75 - P.q25
    P = P[P.pairs >= MIN_PAIRS].copy()
    P["part"] = part_of(P.s)
    return P.rename(columns={"pre": "cell"}), E


def extra_aedes(which, R, P):
    d = IT.run_dir(which)
    X = pd.DataFrame(index=R.index)
    K = pd.read_parquet(os.path.join(d, "input_types_contacts.parquet"))
    for fam, reg in SIDE.items():
        k = K[(K.fam == fam) & (K.reg == reg)]
        o = k[k.dir == "out"].groupby("cell").w.sum().reindex(R.index).fillna(0)
        i = k[k.dir == "in"].groupby("cell").w.sum().reindex(R.index).fillna(0)
        X[f"back_{fam}"] = (i / o).where(o >= 8)
    conn = pd.read_parquet(os.path.join(d, "frame_conn.parquet"))
    ci = conn[(conn.dir == "in") & conn.cell.isin(R.index)]
    lm = ci[ci.group.isin(LS)].pivot_table(index="cell", columns="group", values="w", aggfunc="sum", fill_value=0).reindex(columns=LS, fill_value=0)
    lm = lm.reindex(R.index).fillna(0)
    X["lamina_in"] = lm.sum(axis=1) / R.n_in.clip(lower=1)
    for x in LS:
        X[f"in_{x}"] = (lm[x] / lm.sum(axis=1)).where(lm.sum(axis=1) >= 5)
    pr = ci[ci.group.isin(["R7", "R8"])].groupby("cell").w.sum().reindex(R.index).fillna(0)
    X["pr_in"] = pr / R.n_in.clip(lower=1)
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    S = S[S.pre.isin(R.index) & S.post.isin(R.index) & (S.pre != S.post)]
    for fam in SIDE:
        for p in PARTS:
            members = set(P.cell[(P.target == fam) & (P.part == p)])
            a = S[S.pre.isin(members)].groupby("post").size().reindex(R.index).fillna(0)
            b = S[S.post.isin(members)].groupby("pre").size().reindex(R.index).fillna(0)
            X[f"from_{fam}_{p}"] = a / R.n_in.clip(lower=1)
            X[f"to_{fam}_{p}"] = b / R.n_out.clip(lower=1)
    return X


def extra_fly(R, P):
    d = IT.run_dir("fly")
    X = pd.DataFrame(index=R.index)
    K = pd.read_parquet(os.path.join(d, "input_types_contacts.parquet"))
    for fam, reg in SIDE.items():
        k = K[(K.fam == fam) & (K.reg == reg)]
        o = k[k.dir == "out"].groupby("cell").w.sum().reindex(R.index).fillna(0)
        i = k[k.dir == "in"].groupby("cell").w.sum().reindex(R.index).fillna(0)
        X[f"back_{fam}"] = (i / o).where(o >= 8)
    Pt = pd.read_parquet(os.path.join(d, "partners.parquet"))
    pi = Pt[(Pt.dir == "in") & Pt.cell.isin(R.index)]
    tot = pi.groupby("cell").w.sum().reindex(R.index).fillna(0)
    lm = pi[pi.ptype.isin(LS)].pivot_table(index="cell", columns="ptype", values="w", aggfunc="sum", fill_value=0).reindex(columns=LS, fill_value=0)
    lm = lm.reindex(R.index).fillna(0)
    X["lamina_in"] = lm.sum(axis=1) / tot.clip(lower=1)
    for x in LS:
        X[f"in_{x}"] = (lm[x] / lm.sum(axis=1)).where(lm.sum(axis=1) >= 5)
    pr = pi[pi.ptype.str.fullmatch(r"R[78].*")].groupby("cell").w.sum().reindex(R.index).fillna(0)
    X["pr_in"] = pr / tot.clip(lower=1)
    return X


def fly_types():
    """The fly control at the level of TYPES. The fly sample holds ~20 cells per type and 480 T4 / T5 spread over the
    eye, so one sampled cell meets about one sampled dendrite: a per-cell position is not available. The position of
    a type comes from ALL its pairs with the sampled dendrites (>= 3 synapses per pair, >= 30 pairs), its measures
    are medians over its sampled cells (>= 5)."""
    from faab.config import fig
    d = IT.run_dir("fly")
    R = pd.read_parquet(os.path.join(d, "input_types_feat.parquet")).set_index("cell")
    R["sel"] = R[[f"os_{s}" for s in IT.SUB]].max(axis=1)
    X = extra_fly(R, None).join(R[[c for c in SHAPE + CONTACTS + ["mo", "mi", "lo_med", "sel"] if c in R]])
    lab = R.label.astype(str)
    F = pd.read_parquet(os.path.join(fig("t4t5"), "fly_input_positions.parquet"))
    F = F[F.axis == "branch"]
    E = F.groupby([F.type.str[:2].rename("target"), "cell", "pre", "pre_type"]).agg(n=("s", "size"), s=("s", "median")).reset_index()
    E = E[E.n >= 3]
    E["s"] = E.s.clip(*IT.CLIP)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    for fam in SIDE:
        e = E[E.target == fam]
        tot = float(e.n.sum())
        T = e.groupby("pre_type").agg(pairs=("s", "size"), s=("s", "median"), q25=("s", lambda v: v.quantile(.25)),
                                      q75=("s", lambda v: v.quantile(.75)), syn=("n", "sum"))
        T = T[T.pairs >= 30]
        T["syn_share"] = T.syn / tot
        T["syn_per_partner"] = T.syn / T.pairs
        T["spread"] = T.q75 - T.q25
        cells = lab.value_counts()
        T = T[[cells.get(t, 0) >= 5 for t in T.index]]
        M = X.groupby(lab).median().reindex(T.index)
        M[[f"in_{x}" for x in LS]] = X.groupby(lab)[[f"in_{x}" for x in LS]].mean().reindex(T.index)
        T = T.join(M).sort_values("s")
        T["part"] = part_of(T.s)
        w = "lat_ME" if fam == "T4" else "lat_LO"
        show = ["part", "pairs", "syn_share", "s", "spread", "syn_per_partner", f"back_{fam}", "sel", w, "n_sites", "r_io",
                "lamina_in"] + [f"in_{x}" for x in LS] + ["mo", "mi", "lo_med", "f_ME", "f_LO", "f_LOP"]
        print(f"\n===== fly, {fam} side: {len(T)} published types with >= 30 pairs and >= 5 sampled cells, by position "
              f"(0 base, 1 tips); they carry {T.syn_share.sum():.0%} of the >= 3-synapse input")
        print(T[[c for c in show if c in T]].round(2).to_string())
        rows = []
        for c in T.drop(columns=["part"]).columns:
            v = T[c].to_numpy(float)
            ok = np.isfinite(v)
            if ok.sum() >= 6 and np.nanstd(v) > 0 and c not in ("s", "q25", "q75"):
                rho, p = spearmanr(v[ok], T.s.to_numpy(float)[ok])
                rows.append(dict(measure=c, types=int(ok.sum()), rho=rho, p=p))
        if rows:
            print("  measures against the type's position, across types (rank correlation), strongest first:")
            print(pd.DataFrame(rows).sort_values("rho", key=np.abs, ascending=False).head(10).round(3).to_string(index=False))
        T.assign(side=fam).to_csv(os.path.join(d, f"input_position_types_{fam}.tsv"), sep="\t")


def icc(cell, x):
    """one-way intraclass correlation of x by cell"""
    f = pd.factorize(cell)[0]
    n = np.bincount(f).astype(float)
    m = np.bincount(f, x) / n
    N, k = len(x), len(n)
    msb = (n * (m - x.mean()) ** 2).sum() / (k - 1)
    msw = ((x - m[f]) ** 2).sum() / (N - k)
    k0 = (N - (n ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def cv(X, y):
    X = np.nan_to_num(np.asarray(X, float), nan=-1.0)
    f = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=4, random_state=0)
    p = cross_val_predict(f, X, y, cv=KFold(5, shuffle=True, random_state=0))
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), spearmanr(p, y)[0]


def main(which):
    d = IT.run_dir(which)
    R = pd.read_parquet(os.path.join(d, "input_types_feat.parquet")).set_index("cell")
    G = pd.read_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t").set_index("cell")
    R["group"] = G.group.reindex(R.index)
    R["sel"] = R[[f"os_{s}" for s in IT.SUB]].max(axis=1)
    P, E = positions(which, R)
    X = extra_aedes(which, R, P)
    X["sel"] = R.sel
    depth = [c for c in R if c[:3] in ("ho_", "hi_", "hl_")] + [c for c in ("mo", "mi", "lo_med") if c in R]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    out = []
    for fam in SIDE:
        q = P[P.target == fam].set_index("cell")
        if len(q) < 40:
            print(f"\n{fam}: only {len(q)} cells with a position, skipped")
            continue
        y = q.s.to_numpy(float)
        Rq, Xq = R.reindex(q.index), X.reindex(q.index)
        own = Xq.assign(partners=q.pairs, syn_per_partner=q.syn_per_partner, spread=q.spread)
        print(f"\n===== {fam} side: {len(q)} input cells with a position (>= {MIN_PAIRS} dendrite partners); parts: "
              f"{q.part.value_counts().reindex(PARTS).fillna(0).astype(int).to_dict()}")
        # 1. prediction per block
        blocks = {"shape": Rq[[c for c in SHAPE if c in Rq]], "depth": Rq[depth], "contacts": Rq[[c for c in CONTACTS if c in Rq]],
                  "not used by the grouping": own.drop(columns=["spread"]),
                  "all": pd.concat([Rq[[c for c in SHAPE + CONTACTS if c in Rq]], Rq[depth], own.drop(columns=["spread"])], axis=1)}
        print("  position predicted from each block (5-fold, R^2 and rank correlation; shuffled = the same with positions shuffled):")
        for k, B in blocks.items():
            r2, rho = cv(B, y)
            print(f"     {k:<26} R^2 {r2:5.2f}   rho {rho:5.2f}")
        r2, rho = cv(blocks["all"], np.random.default_rng(0).permutation(y))
        print(f"     {'all, shuffled':<26} R^2 {r2:5.2f}   rho {rho:5.2f}")
        # 2. single measures
        M = pd.concat([Rq[[c for c in SHAPE + CONTACTS + ["mo", "mi", "lo_med"] if c in Rq]], own], axis=1)
        rows = []
        for c in M:
            v = M[c].to_numpy(float)
            ok = np.isfinite(v)
            if ok.sum() < 40 or np.nanstd(v) == 0:
                continue
            rho, p = spearmanr(v[ok], y[ok])
            med = M[c].groupby(q.part).median().reindex(PARTS)
            rows.append(dict(measure=c, n=int(ok.sum()), rho=rho, p=p, **{k: med[k] for k in PARTS}))
        T = pd.DataFrame(rows).sort_values("rho", key=np.abs, ascending=False)
        print("  single measures (median per part, rank correlation with the position), strongest first:")
        print(T.head(28).round(3).to_string(index=False))
        T.assign(side=fam).to_csv(os.path.join(d, f"input_position_measures_{fam}.tsv"), sep="\t", index=False)
        # 3. groups inside each part
        gg = Rq.group
        syn = q.syn
        rows = []
        for p in PARTS:
            m = (q.part == p).to_numpy()
            tot = float(syn[m].sum())
            for g, idx in gg[m].groupby(gg[m]).groups.items():
                if len(idx) < (5 if which == "fly" else 12):
                    continue
                o, r = own.loc[idx], Rq.loc[idx]
                rows.append(dict(part=p, group=g, cells=len(idx), syn_share=float(syn.loc[idx].sum()) / tot if tot else np.nan,
                                 s=q.s.loc[idx].median(), spread=o.spread.median(), partners=o.partners.median(),
                                 syn_per_partner=o.syn_per_partner.median(), back=o[f"back_{fam}"].median(), sel=o.sel.median(),
                                 width=r["lat_ME" if fam == "T4" else "lat_LO"].median(), sites=r.n_sites.median(),
                                 lamina_in=o.lamina_in.median(), **{f"in_{x}": o[f"in_{x}"].mean() for x in LS},
                                 n_lam=int(o.in_L1.notna().sum()),
                                 **{c: o[c].median() for c in o if c.startswith(f"from_{fam}_") or c.startswith(f"to_{fam}_")}))
        T3 = pd.DataFrame(rows)
        print(f"  groups inside each part (syn_share = share of the part's synapses onto {fam}; back = synapses back from {fam} "
              f"per synapse onto it; sel = largest a-d share; width in dendrite widths; in_L* over the n_lam cells with lamina input):")
        print(T3.round(2).to_string(index=False))
        T3.assign(side=fam).to_csv(os.path.join(d, f"input_position_groups_{fam}.tsv"), sep="\t", index=False)
        # 4. is the position a property of the CELL inside one group (hidden sub-groups), and what goes with it there
        e = E[(E.target == fam) & E.pre.isin(q.index)]
        print("  inside one group: share of the spread of positions that is BETWEEN cells (0 = every cell of the group "
              "sits anywhere, 1 = each cell keeps one position; null = positions shuffled among the group's pairs), and "
              "the measures that go with a cell's position inside the group (rank correlation, p < 0.001 only):")
        for g, idx in gg.groupby(gg).groups.items():
            if len(idx) < 60:
                continue
            eg = e[e.pre.isin(idx)]
            ic = icc(eg.pre.to_numpy(), eg.s.to_numpy(float))
            rs = np.random.default_rng(0)
            null = np.array([icc(eg.pre.to_numpy(), rs.permutation(eg.s.to_numpy(float))) for _ in range(100)])
            hits = []
            for c in M:
                v = M.loc[idx, c].to_numpy(float)
                ok = np.isfinite(v)
                if ok.sum() >= 40 and np.nanstd(v[ok]) > 0 and c != "spread":
                    rho, p = spearmanr(v[ok], q.s.loc[idx].to_numpy(float)[ok])
                    if p < 0.001:
                        hits.append((abs(rho), f"{c} {rho:+.2f}"))
            print(f"     {g}: {len(idx)} cells, {len(eg)} pairs: between cells {ic:.2f} (null {np.median(null):.2f}, max {null.max():.2f}); "
                  f"{', '.join(h for _, h in sorted(hits, reverse=True)[:8]) or 'none'}")
        out.append(pd.concat([q[["s", "part", "pairs", "syn", "syn_per_partner", "spread"]].add_prefix(f"{fam}_"), ], axis=1))
    if out:
        C = pd.concat(out, axis=1).join(X).join(R[["group"]])
        C.reset_index().rename(columns={"index": "cell"}).to_csv(os.path.join(d, "input_position_cells.tsv"), sep="\t", index=False)
        print("written", os.path.join(d, "input_position_cells.tsv"))


if __name__ == "__main__":
    fly_types() if sys.argv[1] == "fly" else main(sys.argv[1])
