"""Do the cells that feed a-like, b-like, c-like, and d-like T4 / T5 cells differ? (David 2026-12-31: "Do there appear
to be any differences between a-like, b-like, c-like, and d-like T4 or T5 cell input cells?")

Network-free, on a run folder of scratch/motion/aedes_gather.py (cells.tsv, syn.parquet, frame_spos.parquet) with the
input groups of input_types.py and the subtype calls of t4t5_direction_calls.py. Dendrite input = synapses onto a
T4 cell in the medulla / onto a T5 cell in the lobula. Tests, each against the same null:
  1. WHO: share of each cell's dendrite input from every input group (and CT1, the large CT1-like cell, other T4 / T5
     cells, pieces), compared between the four subtypes
  2. SINGLE CELLS: does an input cell give its synapses to one subtype more than its neighbors do (distance of its
     a / b / c / d shares from its group's shares)
  3. WHERE: position of each group's synapses along the dendrite (0 base, 1 tips), per subtype
  4. BACK: synapses from the dendrite onto CT1 / the large CT1-like cell, and T4 -> T4 / T5 -> T5 by subtype pair
  +  POSITIVE CONTROL: the same test 2 on the cells T4 / T5 feed in the lobula plate, where the subtypes sit in
     different layers, so the selectivity must be large if the test has power
NULL = subtype labels shuffled among T4 (or T5) cells of the same neighborhood (k-means bins of ~40 dendrites on the
dendrite position). This keeps every cell's wiring and the local mix of subtypes (the subtypes are not sampled evenly
over the eye, and neither are the input groups) and breaks only which cell carries which label.
Usage: input_subtype_tests.py RUN CALLS.tsv"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import input_types as IT  # noqa: E402

SUB = IT.SUB
SIDE = {"T4": "ME", "T5": "LO"}
WIDE = {648518347578083989: "CT1", 648518347537064313: "CT1-like (large)"}  # roots at the run's checkpoint (v606)
N_SHUF = 500
MIN_IN = 40  # dendrite input synapses for a cell to count in test 1
RNG = np.random.default_rng(0)
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)


def local_bins(xyz, per=40):
    return KMeans(max(4, len(xyz) // per), n_init=4, random_state=0).fit_predict(xyz)


def shuffles(lab, bins, n=N_SHUF):
    idx = [np.flatnonzero(bins == b) for b in np.unique(bins)]
    for _ in range(n):
        out = lab.copy()
        for i in idx:
            out[i] = lab[RNG.permutation(i)]
        yield out


def by_label(lab, X):
    """mean of the rows of X per label 0..3 -> (4, columns)"""
    return np.vstack([X[lab == j].mean(0) if (lab == j).any() else np.full(X.shape[1], np.nan) for j in range(4)])


def pval(obs, null):
    null = np.asarray(null)
    return (1 + (null >= obs).sum(0)) / (1 + len(null))


def selectivity(pre_i, post_i, w, lab, n_pre, grp):
    """per input cell: counts by subtype (n_pre, 4) and D = half the summed distance of its shares from the pooled
    shares of its group (grp = group index per input cell)"""
    C = np.zeros((n_pre, 4))
    np.add.at(C, (pre_i, lab[post_i]), w)
    P = C / C.sum(1, keepdims=True)
    G = np.zeros((grp.max() + 1, 4))
    np.add.at(G, grp, C)
    G = G / G.sum(1, keepdims=True)
    return 0.5 * np.abs(P - G[grp]).sum(1), G


def main(run, calls_path):
    d = IT.run_dir(run)
    cells = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", low_memory=False)
    calls = pd.read_csv(calls_path, sep="\t")
    calls = calls[calls.subtype.isin(SUB)]
    sub = dict(zip(calls.root.astype("int64"), calls.subtype))
    G = pd.read_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t").set_index("cell").group
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post", "qx", "qy", "qz", "reg"])
    set_of = dict(zip(cells.id.astype("int64"), cells.set))
    names = {"T4": "other T4 cells", "T5": "other T5 cells", "LMC": "lamina cells / photoreceptors",
             "PR": "lamina cells / photoreceptors", "cand": "input cells in no group (pieces, wide cells)"}

    def klass(ids):
        s = pd.Series(np.asarray(ids))
        k = s.map(WIDE)
        k = k.where(k.notna(), s.map(G))
        k = k.where(k.notna(), s.map(set_of).map(names))
        return k.fillna("cells outside the set (small pieces)").to_numpy()

    spos = pd.read_parquet(os.path.join(d, "frame_spos.parquet")).rename(columns={"cell": "pre"})
    spos["s"] = spos.s.clip(*IT.CLIP)
    out = []
    for fam, reg in SIDE.items():
        ids = np.array(sorted(i for i in cells.id[cells.set == fam].astype("int64") if i in sub))
        E = S[S.post.isin(ids) & (S.reg == reg)].copy()
        E["k"] = klass(E.pre)
        n_in = E.groupby("post").size()
        keep = n_in.index[n_in >= 10].to_numpy()  # a dendrite position needs a few synapses
        E = E[E.post.isin(keep)]
        cen = E.groupby("post")[["qx", "qy", "qz"]].mean().loc[keep]
        lab = np.array([SUB.index(sub[i]) for i in keep])
        bins = local_bins(cen.to_numpy())
        pos = {c: i for i, c in enumerate(keep)}
        print(f"\n{'=' * 100}\n{fam}: {len(ids)} cells with an a-d call, {len(keep)} with >= 10 dendrite input synapses "
              f"in the {reg} ({len(E):,} synapses); {len(np.unique(bins))} neighborhoods")
        print("  cells per subtype:", dict(zip(SUB, np.bincount(lab, minlength=4))),
              "| median dendrite input synapses:", {s: int(n_in.loc[keep][lab == j].median()) for j, s in enumerate(SUB)})

        # ---- 1. who feeds each subtype
        C = pd.crosstab(E.post, E.k).reindex(keep).fillna(0)
        big = (C.sum(1) >= MIN_IN).to_numpy()
        top = C.sum().sort_values(ascending=False)
        top = list(top.index[top / top.sum() >= 0.01])
        for title, cols in [("share of all dendrite input", top),
                            ("share of the input from cells in a group, CT1, and the large CT1-like cell",
                             [c for c in top if c[:1] == "g" or c in WIDE.values()])]:
            base = C.sum(1) if cols is top else C[[c for c in C.columns if c[:1] == "g" or c in WIDE.values()]].sum(1)
            ok = big & (base.to_numpy() >= (MIN_IN if cols is top else 20))
            P = (C[cols].to_numpy() / np.maximum(base.to_numpy(), 1)[:, None])[ok]
            l1, b1 = lab[ok], bins[ok]
            obs = by_label(l1, P)
            rng_obs = np.nanmax(obs, 0) - np.nanmin(obs, 0)
            null = [by_label(x, P) for x in shuffles(l1, b1)]
            rng_null = np.array([np.nanmax(x, 0) - np.nanmin(x, 0) for x in null])
            T = pd.DataFrame(obs.T * 100, index=cols, columns=[f"{s}-like" for s in SUB]).round(1)
            T["spread"] = (rng_obs * 100).round(1)
            T["spread if labels shuffled"] = (rng_null.mean(0) * 100).round(1)
            T["p"] = pval(rng_obs, rng_null).round(3)
            print(f"\n  1. {fam}: {title} (% per cell, mean over {ok.sum()} cells; subtype counts "
                  f"{dict(zip(SUB, np.bincount(l1, minlength=4)))})")
            print(T.to_string())
            out.append(T.assign(side=fam, test=title).reset_index().rename(columns={"index": "source"}))

        # ---- 2. single input cells
        pr = E[E.k.astype(str).str[:1] == "g"].groupby(["pre", "post", "k"]).size().rename("w").reset_index()
        tot = pr.groupby("pre").agg(w=("w", "sum"), n=("post", "size"))
        sel = tot.index[(tot.w >= 20) & (tot.n >= 5)]
        pr = pr[pr.pre.isin(sel)]
        pre_ids = np.array(sorted(pr.pre.unique()))
        pi = {c: i for i, c in enumerate(pre_ids)}
        pre_i, post_i, w = pr.pre.map(pi).to_numpy(), pr.post.map(pos).to_numpy(), pr.w.to_numpy(float)
        gname = pr.drop_duplicates("pre").set_index("pre").k.reindex(pre_ids).to_numpy()
        gl = sorted(set(gname))
        grp = np.array([gl.index(g) for g in gname])
        D, Gs = selectivity(pre_i, post_i, w, lab, len(pre_ids), grp)
        Dn, Gn = zip(*[selectivity(pre_i, post_i, w, x, len(pre_ids), grp) for x in shuffles(lab, bins, 200)])
        Dn, Gn = np.array(Dn), np.array(Gn)
        rows = []
        for j, g in enumerate(gl):
            m = grp == j
            if m.sum() < 15:
                continue
            o, nu = D[m].mean(), Dn[:, m].mean(1)
            ind = ((1 + (Dn[:, m] >= D[m]).sum(0)) / (1 + len(Dn)) < 0.05).mean()
            z = (Gs[j] - Gn[:, j].mean(0)) / Gn[:, j].std(0)
            rows.append(dict(group=g, cells=int(m.sum()), D=round(o, 3), D_shuffled=round(nu.mean(), 3),
                             p=round(float(pval(o, nu)), 3), cells_selective=f"{ind:.0%}",
                             **{f"to_{s}": f"{Gs[j][i]:.0%} (x{Gs[j][i] / Gn[:, j, i].mean():.2f}, z {z[i]:+.1f})"
                                for i, s in enumerate(SUB)}))
        T = pd.DataFrame(rows)
        print(f"\n  2. {fam}: single input cells (>= 20 synapses onto >= 5 typed dendrites). D = distance of a cell's "
              "a / b / c / d shares from its group's (0 = same); 'cells_selective' = cells beyond their own shuffled "
              "95% (5% expected); to_x = the group's share to x (x times the shuffled share, z)")
        print(T.to_string(index=False))
        out.append(T.assign(side=fam, test="single cells"))

        # ---- 3. where on the dendrite
        Pp = spos[(spos.target == fam) & spos.post.isin(keep)]
        Pp = Pp.groupby(["post", "pre"]).agg(n=("s", "size"), s=("s", "median")).reset_index()
        Pp = Pp[Pp.n >= 3]
        Pp["k"], Pp["sub"] = klass(Pp.pre), Pp.post.map(sub)
        rows = []
        for g, q in Pp.groupby("k"):
            if len(q) < 200 or q["sub"].value_counts().reindex(SUB).fillna(0).min() < 25:
                continue
            med = q.groupby("sub").s.median().reindex(SUB)
            # null: shuffle the dendrites' labels locally, the same way
            pp = q.post.map(pos).to_numpy()
            sv = q.s.to_numpy()

            def spread(l):
                m = [np.median(sv[l[pp] == j]) for j in range(4) if (l[pp] == j).any()]
                return max(m) - min(m)
            nu = np.array([spread(x) for x in shuffles(lab, bins, 200)])
            rows.append(dict(source=g, pairs=len(q), **{f"{s}-like": round(med[s], 2) for s in SUB},
                             spread=round(spread(lab), 2), spread_shuffled=round(nu.mean(), 2),
                             p=round(float(pval(spread(lab), nu)), 3), kruskal_p=f"{kruskal(*[q.s[q['sub'] == s] for s in SUB]).pvalue:.1e}"))
        T = pd.DataFrame(rows).sort_values("pairs", ascending=False)
        print(f"\n  3. {fam}: where each source's synapses sit on the dendrite (0 base, 1 tips; median over pairs with >= 3 "
              "synapses), per subtype")
        print(T.to_string(index=False))
        out.append(T.assign(side=fam, test="position"))

        # ---- 4. back onto CT1 / CT1-like, and T4 -> T4 (T5 -> T5) by subtype pair
        B = S[S.pre.isin(keep) & S.post.isin(list(WIDE)) & (S.reg == reg)]
        Bc = pd.crosstab(B.pre, B.post.map(WIDE)).reindex(keep).fillna(0)
        for col in Bc.columns:
            X = np.c_[Bc[col].to_numpy(), (Bc[col].to_numpy() >= 3).astype(float)]
            obs = by_label(lab, X)
            nul = np.array([by_label(x, X) for x in shuffles(lab, bins, 200)])
            r_o, r_n = obs.max(0) - obs.min(0), nul.max(1) - nul.min(1)
            print(f"\n  4. {fam} -> {col} in the {reg}: synapses per cell " + ", ".join(f"{s} {obs[j, 0]:.2f}" for j, s in enumerate(SUB))
                  + f" (p {pval(r_o, r_n)[0]:.3f}); cells with >= 3 " + ", ".join(f"{s} {obs[j, 1]:.0%}" for j, s in enumerate(SUB))
                  + f" (p {pval(r_o, r_n)[1]:.3f})")
        TT = E[E.pre.isin(keep)].groupby(["pre", "post"]).size().rename("w").reset_index()
        a, b, ww = TT.pre.map(pos).to_numpy(), TT.post.map(pos).to_numpy(), TT.w.to_numpy(float)

        def mat(l):
            M = np.zeros((4, 4))
            np.add.at(M, (l[a], l[b]), ww)
            return M
        M = mat(lab)
        Mn = np.array([mat(x) for x in shuffles(lab, bins, 200)])
        same, same_n = np.trace(M) / M.sum(), np.array([np.trace(x) / x.sum() for x in Mn])
        print(f"\n  4. {fam} -> {fam} in the {reg}: {int(M.sum()):,} synapses; between cells of the SAME subtype {same:.0%} "
              f"(shuffled {same_n.mean():.0%} +- {same_n.std():.1%}, p {float(pval(same, same_n)):.3f}). Observed / shuffled by pair "
              "(rows from, columns onto):")
        print(pd.DataFrame(M / Mn.mean(0), index=SUB, columns=SUB).round(2).to_string())

        # ---- positive control: the cells this family feeds in the lobula plate
        O = S[S.pre.isin(keep) & (S.reg == "LOP")].groupby(["post", "pre"]).size().rename("w").reset_index()
        tot = O.groupby("post").agg(w=("w", "sum"), n=("pre", "size"))
        O = O[O.post.isin(tot.index[(tot.w >= 20) & (tot.n >= 5)])]
        tids = np.array(sorted(O.post.unique()))
        ti = {c: i for i, c in enumerate(tids)}
        t_i, p_i, w = O.post.map(ti).to_numpy(), O.pre.map(pos).to_numpy(), O.w.to_numpy(float)
        one = np.zeros(len(tids), int)
        D, _ = selectivity(t_i, p_i, w, lab, len(tids), one)
        Dn = np.array([selectivity(t_i, p_i, w, x, len(tids), one)[0] for x in shuffles(lab, bins, 100)])
        ind = ((1 + (Dn >= D).sum(0)) / (1 + len(Dn)) < 0.05).mean()
        print(f"\n  POSITIVE CONTROL, {fam} outputs in the lobula plate: {len(tids)} target cells; D {D.mean():.3f} vs "
              f"shuffled {Dn.mean():.3f} (p {float(pval(D.mean(), Dn.mean(1))):.3f}); cells beyond their own shuffled 95%: {ind:.0%}")
    T = pd.concat(out, ignore_index=True)
    p = os.path.join(d, "input_subtype_tests.tsv")
    T.to_csv(p, sep="\t", index=False)
    print("\nwritten", p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
