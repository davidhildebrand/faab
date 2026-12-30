"""Are the cells that feed the TIPS, the MIDDLE and the BASE of the T4 / T5 dendrites different in MORPHOLOGY, so that
morphology could sub-cluster them (David 2026-12-30: "if the morphology of the input cells to T4 tips / middle /
base (non-wide) or the T5 equivalent are distinct or if they are similar")?

Morphology here = what a cell's own synapse sites say about its arbors (input_types.py features), with NO wiring:
  arbor layout    size, share of its sites per neuropil (LA / ME / LO / LOP / elsewhere), how far it reaches along the
                  medulla columns (5 / 50 / 95% depth), how wide it is across them in ME, LO and LOP
  layer profile   where along the medulla's depth its output and its input sites sit (12 bins each), and its lobula
                  sites relative to the T5 dendrite layer (6 bins)
Wide cells (wider than WIDE dendrite widths on that side, or the wide lobula plate group) are left out.

  A  who the input cells are, per part of the dendrite (share of the >= 3-synapse input): lamina cells, medulla-only
     cells, medulla + lobula cells ... (answers "are the T4 tips fed by LMCs?")
  B  pair level, no grouping involved: can the morphology of the input cell tell whether a contact sits at the tips,
     the middle or the base of that dendrite (cross-validated by cell, AUC; 0.5 = no)? Same test on the fly.
  C  morphology-only clusters of the input cells of one side, against the parts
  D  inside each big group: does morphology split it (stability of a 2- / 3-way split), and do the halves sit at
     different positions?
  E  share of the spread of positions that lies between types (fly) / between groups (Aedes)
and one figure: the layer profiles per part, Aedes over fly.
Usage: input_morph_tests.py RUN"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold, cross_val_predict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import input_types as IT  # noqa: E402
import input_position_tests as PT  # noqa: E402
from faab.config import fig  # noqa: E402

PARTS = PT.PARTS
SIDE = PT.SIDE
WIDE = 2.0
PIECE = 300
LAYOUT = ["n_sites", "f_LA", "f_ME", "f_LO", "f_LOP", "f_else", "d05", "d50", "d95", "lat_ME", "lat90_ME", "lat_LO", "lat_LOP"]
COL = {"tips": "#E69F00", "middle": "#56B4E9", "base": "#CC79A7"}
rs = np.random.default_rng(0)


def load(which):
    d = IT.run_dir(which)
    R = pd.read_parquet(os.path.join(d, "input_types_feat.parquet")).set_index("cell")
    if which == "fly":
        R["group"] = R.label.astype(str)
    else:
        G = pd.read_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t").set_index("cell")
        R["group"] = G.group.reindex(R.index)
    E = IT.pair_positions(which)
    E["part"] = PT.part_of(E.s)
    return R, E


def profile_cols(R):
    return [c for c in R if c[:3] in ("ho_", "hi_", "hl_")]


def wide_cells(R, fam, which):
    w = R["lat_ME" if fam == "T4" else "lat_LO"]
    m = w > WIDE
    if which != "fly":
        m = m | (R.group == "g13")
    return set(R.index[m.fillna(False)])


# ------------------------------------------------------------------ A. who the input cells are
def kind_table(run, R, E):
    from features import GIANT
    C = pd.read_csv(os.path.join(IT.run_dir(run), "cells.tsv"), sep="\t")
    cset = dict(zip(C.id, C.set))
    nt = dict(zip(C.id, pd.to_numeric(C.n_t45, errors="coerce")))

    def kind(c):
        s = cset.get(c)
        if s == "LMC":
            return "1 lamina cell (LMC list)"
        if s in ("T4", "T5"):
            return "7 another T4 / T5"
        if s is None:
            return "9 not in the run's cell list"
        if c not in R.index:
            return "6 wide-field cell (>= 1000 synapses onto T4 / T5)" if (nt.get(c) or 0) >= GIANT else "8 piece too small for a shape (< 80 sites)"
        r = R.loc[c]
        if r.f_LA >= 0.10:
            return "2 cell with a lamina arbor (>= 10% of its sites)"
        lo, lop = r.f_LO >= 0.10, r.f_LOP >= 0.10
        if lo and lop:
            return "5 medulla / lobula / lobula plate cell"
        if lop:
            return "5 cell with a lobula plate arbor"
        if lo and r.f_ME >= 0.10:
            return "4 medulla + lobula cell (Tm-like)"
        if lo:
            return "4 lobula-only cell or piece"
        return "3 medulla-only cell (Mi-like)"
    kinds = {c: kind(c) for c in E.pre.unique()}
    print("\n===== A. who feeds each part (share of the synapses of >= 3-synapse contacts; a contact's part is where it "
          "sits on that dendrite)")
    for fam in SIDE:
        e = E[E.target == fam].copy()
        e["kind"] = e.pre.map(kinds)
        T = e.pivot_table(index="kind", columns="part", values="n", aggfunc="sum", fill_value=0).reindex(columns=PARTS, fill_value=0)
        n = e.groupby("kind").pre.nunique().rename("cells")
        T = (T / T.sum()).round(3)
        T.index = [k[2:] for k in T.index]
        n.index = [k[2:] for k in n.index]
        print(f"  {fam} side, {len(e):,} contacts, {int(e.n.sum()):,} synapses:")
        print(T.join(n).to_string())
    return kinds


# ------------------------------------------------------------------ B. pair level
def pair_auc(X, e, a, b, shuffle=False):
    q = e[e.part.isin([a, b])]
    cells = q.pre.unique()
    y = (q.part == b).to_numpy(int)
    if len(cells) < 20 or min(y.sum(), (1 - y).sum()) < 25:
        return np.nan, len(q), len(cells)
    src = dict(zip(cells, rs.permutation(cells))) if shuffle else dict(zip(cells, cells))
    Xq = np.nan_to_num(X.reindex(q.pre.map(src)).to_numpy(float), nan=-1.0)
    f = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=4, random_state=0)
    p = cross_val_predict(f, Xq, y, cv=GroupKFold(5), groups=q.pre.to_numpy(), method="predict_proba")[:, 1]
    return roc_auc_score(y, p), len(q), len(cells)


def section_b(which, R, E):
    print(f"\n===== B. {which}: does the input cell's morphology tell where its contact sits on the dendrite? "
          f"(AUC, cross-validated by cell; 0.5 = no; shuffled = cells' morphologies swapped)")
    sets = {"arbor layout": [c for c in LAYOUT if c in R], "layer profile": profile_cols(R)}
    sets["both"] = sets["arbor layout"] + sets["layer profile"]
    rows = []
    for fam in SIDE:
        e0 = E[(E.target == fam) & E.pre.isin(R.index)]
        wide = wide_cells(R, fam, which)
        e = e0[~e0.pre.isin(wide)]
        big = e[e.pre.map(R.n_sites) >= PIECE]
        print(f"  {fam} side: {len(e0):,} contacts of {e0.pre.nunique()} cells with a shape; wide cells left out "
              f"{e0.pre.isin(wide).mean():.0%} of contacts ({len(set(e0.pre) & wide)} cells); pieces under {PIECE} sites "
              f"{1 - len(big) / max(len(e), 1):.0%} of the rest")
        for name, ee in (("non-wide cells", e), (f"non-wide, >= {PIECE} sites", big)):
            for a, b in (("middle", "tips"), ("base", "middle"), ("base", "tips")):
                r = dict(side=fam, cells=name, pair=f"{a} vs {b}")
                for k, cols in sets.items():
                    r[k], r["contacts"], r["n_cells"] = pair_auc(R[cols], ee, a, b)
                r["shuffled"] = pair_auc(R[sets["both"]], ee, a, b, shuffle=True)[0]
                rows.append(r)
    T = pd.DataFrame(rows)
    print(T.round(2).to_string(index=False))
    return T


# ------------------------------------------------------------------ C. morphology-only clusters
def morph_embed(R):
    return IT.embed(IT.blocks(R), ["shape", "depth"])


def section_c(which, R, E, k=6):
    print(f"\n===== C. {which}: morphology-only clusters (Ward, {k} per side) of the non-wide input cells with >= {PIECE} "
          f"sites, against the parts (of_part = share of that part's synapses that the cluster gives)")
    for fam in SIDE:
        wide = wide_cells(R, fam, which)
        e = E[(E.target == fam) & E.pre.isin(R.index) & ~E.pre.isin(wide)]
        e = e[e.pre.map(R.n_sites) >= PIECE]
        ids = e.pre.unique()
        if len(ids) < 60:
            print(f"  {fam}: only {len(ids)} cells, skipped")
            continue
        Rq = R.loc[ids]
        lab = pd.Series(IT.ward(morph_embed(Rq), k), index=ids)
        e = e.assign(cl=e.pre.map(lab))
        tot = e.groupby("part").n.sum().reindex(PARTS)
        rows = []
        for c, g in e.groupby("cl"):
            r = Rq.loc[lab.index[lab == c]]
            byp = g.groupby("part").n.sum().reindex(PARTS).fillna(0)
            top = r.group.value_counts()
            rows.append(dict(cluster=f"m{c + 1}", cells=len(r), position=g.s.median(),
                             **{f"of_{p}": byp[p] / tot[p] for p in PARTS},
                             top_group=f"{top.index[0]} {top.iloc[0] / len(r):.0%}" if len(top) else "",
                             sites=r.n_sites.median(), d05=r.d05.median(), d50=r.d50.median(), d95=r.d95.median(),
                             width_ME=r.lat_ME.median(), width_LO=r.lat_LO.median(), f_ME=r.f_ME.median(),
                             f_LO=r.f_LO.median(), f_LOP=r.f_LOP.median()))
        T = pd.DataFrame(rows).sort_values("position")
        print(f"  {fam} side, {len(ids)} cells:")
        print(T.round(2).to_string(index=False))


# ------------------------------------------------------------------ D. inside the big groups
def section_d(which, R, E, min_cells=150):
    print(f"\n===== D. {which}: does morphology split a big group, and do the halves sit at different positions? "
          f"(stability = agreement of the split on random 80% of the cells, 1 = the same split every time; silhouette "
          f"near 0 = one cloud; between = share of the spread of contact positions between the halves)")
    cols = [c for c in LAYOUT if c in R] + profile_cols(R)
    for fam in SIDE:
        e0 = E[(E.target == fam) & E.pre.isin(R.index)]
        cnt = R.loc[e0.pre.unique()].group.value_counts()
        for g in cnt.index[cnt >= min_cells]:
            ids = [c for c in e0.pre.unique() if R.group.get(c) == g and R.n_sites.get(c) >= PIECE]
            if len(ids) < min_cells:
                continue
            Rg = R.loc[ids]
            Z = morph_embed(Rg)
            for k in (2, 3):
                lab = IT.ward(Z, k)
                st = []
                for s in range(8):
                    idx = np.random.default_rng(s + 1).choice(len(Z), int(0.8 * len(Z)), replace=False)
                    st.append(adjusted_rand_score(lab[idx], IT.ward(Z[idx], k)))
                L = pd.Series(lab, index=ids)
                eg = e0[e0.pre.isin(ids)]
                cl = eg.pre.map(L).to_numpy()
                med = eg.groupby(cl).s.median()
                sizes = L.value_counts().sort_index()
                txt = ""
                if k == 2:
                    z = (Rg[cols] - Rg[cols].mean()) / (Rg[cols].std() + 1e-9)
                    dz = (z[lab == 1].median() - z[lab == 0].median()).sort_values(key=np.abs, ascending=False).head(4)
                    txt = "; differ most in " + ", ".join(f"{c} {v:+.1f} sd" for c, v in dz.items())
                print(f"  {fam} side {g} ({len(ids)} cells), {k}-way: sizes {sizes.tolist()}, stability {np.mean(st):.2f}, "
                      f"silhouette {silhouette_score(Z, lab):.2f}, positions {[round(float(v), 2) for v in med]}, "
                      f"between {IT.eta2(eg.s.to_numpy(float), cl):.3f}{txt}")


# ------------------------------------------------------------------ F. the stable splits: what they are, are they regional
def section_f(run, R, E, min_cells=150, min_stab=0.75):
    from scipy.spatial import cKDTree
    d = IT.run_dir(run)
    W = pd.read_csv(os.path.join(d, "input_position_cells.tsv"), sep="\t").set_index("cell")
    Ti = pd.read_parquet(os.path.join(d, "frame_t45_in.parquet"))
    print(f"\n===== F. {run}: the stable morphology splits inside the big groups (stability >= {min_stab}): what the "
          f"sub-groups are, wiring measures that the split did not use, and whether they are mixed across the eye "
          f"(same-neighbor = share of a cell's 6 nearest group members, by where it contacts the dendrites, that are in "
          f"its own sub-group; equal to the shuffled value = mixed, far above = regional, below = they avoid their own kind)")
    for fam, reg in SIDE.items():
        t = Ti[(Ti.reg == reg) & Ti.post_type.astype(str).str.startswith(fam)]
        cen = t.groupby("pre")[["x", "y", "z"]].median()
        e0 = E[(E.target == fam) & E.pre.isin(R.index)]
        cnt = R.loc[e0.pre.unique()].group.value_counts()
        for g in cnt.index[cnt >= min_cells]:
            ids = [c for c in e0.pre.unique() if R.group.get(c) == g and R.n_sites.get(c) >= PIECE]
            if len(ids) < min_cells:
                continue
            Rg = R.loc[ids]
            Z = morph_embed(Rg)
            best = (0, None)
            for k in (2, 3):
                lab = IT.ward(Z, k)
                st = np.mean([adjusted_rand_score(lab[idx], IT.ward(Z[idx], k)) for idx in
                              (np.random.default_rng(s + 1).choice(len(Z), int(0.8 * len(Z)), replace=False) for s in range(8))])
                if st > best[0]:
                    best = (st, k)
            if best[0] < min_stab:
                print(f"  {fam} side {g} ({len(ids)} cells): no stable split (best stability {best[0]:.2f})")
                continue
            k = best[1]
            L = pd.Series(IT.ward(Z, k), index=ids)
            eg = e0[e0.pre.isin(ids)]
            rows = []
            for c in range(k):
                m = L.index[L == c]
                r, w = Rg.loc[m], W.reindex(m)
                lam = w[[f"in_{x}" for x in PT.LS]]
                rows.append(dict(sub=f"{g}.{c + 1}", cells=len(m), position=eg.s[eg.pre.isin(m)].median(),
                                 sites=r.n_sites.median(), d05=r.d05.median(), d50=r.d50.median(), d95=r.d95.median(),
                                 out_depth=r.mo.median(), in_depth=r.mi.median(), width_ME=r.lat_ME.median(),
                                 width_LO=r.lat_LO.median(), f_ME=r.f_ME.median(), f_LO=r.f_LO.median(),
                                 in_share=r.r_io.median(), partners=w[f"{fam}_pairs"].median(),
                                 syn_per_partner=w[f"{fam}_syn_per_partner"].median(), back=w[f"back_{fam}"].median(),
                                 out_T4_ME=r.out_T4_ME.median(), out_T5_LO=r.out_T5_LO.median(),
                                 **{f"in_{x}": lam[f"in_{x}"].mean() for x in PT.LS}, n_lam=int(lam.in_L1.notna().sum())))
            P = cen.reindex(ids).dropna()
            lab = L.reindex(P.index).to_numpy()
            dist, nb = cKDTree(P.to_numpy(float)).query(P.to_numpy(float), k=7)
            nb = nb[:, 1:]
            same = float((lab[nb] == lab[:, None]).mean())
            sh = np.array([(p[nb] == p[:, None]).mean() for p in (rs.permutation(lab) for _ in range(200))])
            print(f"  {fam} side {g} ({len(ids)} cells), {k}-way, stability {best[0]:.2f}: same-neighbor {same:.2f}, shuffled "
                  f"{sh.mean():.2f} +- {sh.std():.2f}; nearest group member {np.median(dist[:, 1]):.1f} um away")
            print(pd.DataFrame(rows).round(2).to_string(index=False))


# ------------------------------------------------------------------ fly, by type (all contacts)
def fly_pairs():
    F = pd.read_parquet(os.path.join(fig("t4t5"), "fly_input_positions.parquet"))
    F = F[F.axis == "branch"]
    Ef = F.groupby([F.type.str[:2].rename("target"), "cell", "pre", "pre_type"]).agg(n=("s", "size"), s=("s", "median")).reset_index()
    Ef = Ef[Ef.n >= 3]
    Ef["s"] = Ef.s.clip(*IT.CLIP)
    Ef["part"] = PT.part_of(Ef.s)
    return Ef


def fly_by_type(R):
    """The fly sample holds ~20 cells per type, so few contacts have an input cell with a shape (section B on the fly
    is underpowered). Here every contact takes the median morphology of its input cell's published TYPE: the upper
    bound that a typing by morphology could reach. Cross-validated by dendrite. Also returns the layer profiles."""
    Ef = fly_pairs()
    cols = [c for c in LAYOUT if c in R] + profile_cols(R)
    cnt = R.group.value_counts()
    med = R.groupby("group")[cols].median()
    prof = R.groupby("group")[profile_cols(R)].mean()
    print("\n===== B (fly, by type): every contact takes the median morphology of its input cell's published type "
          "(types with >= 5 sampled cells, wide types left out); AUC cross-validated by dendrite")
    data = {}
    for fam in SIDE:
        f0 = Ef[Ef.target == fam]
        wcol = "lat_ME" if fam == "T4" else "lat_LO"
        ok = [t for t in cnt.index[cnt >= 5] if not med.loc[t, wcol] > WIDE]
        f = f0[f0.pre_type.isin(ok)]
        print(f"  {fam} side: {len(f):,} of {len(f0):,} contacts from {f.pre_type.nunique()} non-wide types with a shape "
              f"({', '.join(sorted(f.pre_type.unique()))})")
        X = np.nan_to_num(med.loc[f.pre_type].to_numpy(float), nan=-1.0)
        for a, b in (("middle", "tips"), ("base", "middle"), ("base", "tips")):
            m = f.part.isin([a, b]).to_numpy()
            y = (f.part[m] == b).to_numpy(int)
            clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=4, random_state=0)
            p = cross_val_predict(clf, X[m], y, cv=GroupKFold(5), groups=f.cell[m].to_numpy(), method="predict_proba")[:, 1]
            print(f"     {a} vs {b}: AUC {roc_auc_score(y, p):.2f} ({int(m.sum()):,} contacts)")
        panels = {"medulla, output sites": [f"ho_{b}" for b in range(len(IT.ME_BINS) - 1)],
                  "medulla, input sites": [f"hi_{b}" for b in range(len(IT.ME_BINS) - 1)]}
        if fam == "T5":
            panels["lobula, all sites"] = [f"hl_{b}" for b in range(len(IT.LO_BINS) - 1)]
        data[fam] = {}
        for name, pc in panels.items():
            data[fam][name] = {}
            for p_ in PARTS:
                q = f[f.part == p_]
                H = prof.loc[q.pre_type, pc].to_numpy(float)
                data[fam][name][p_] = (H * q.n.to_numpy(float)[:, None]).sum(axis=0) / q.n.sum()
    return data


# ------------------------------------------------------------------ E. between types / groups
def section_e(R, E):
    Ef = fly_pairs()
    print("\n===== E. share of the spread of contact positions that lies BETWEEN types (fly, published types with >= 30 "
          "contacts) and between groups (Aedes, groups with >= 30 contacts)")
    for fam in SIDE:
        f = Ef[Ef.target == fam]
        keep = f.pre_type.value_counts()
        f = f[f.pre_type.isin(keep.index[keep >= 30])]
        a = E[(E.target == fam) & E.pre.isin(R.index)].copy()
        a["group"] = a.pre.map(R.group)
        a = a[a.group.notna()]
        keep = a.group.value_counts()
        a = a[a.group.isin(keep.index[keep >= 30])]
        print(f"  {fam} side: fly {IT.eta2(f.s.to_numpy(float), f.pre_type.to_numpy()):.2f} ({f.pre_type.nunique()} types, "
              f"{len(f):,} contacts, spread of positions sd {f.s.std():.2f}); Aedes {IT.eta2(a.s.to_numpy(float), a.group.to_numpy()):.2f} "
              f"({a.group.nunique()} groups, {len(a):,} contacts, sd {a.s.std():.2f})")


# ------------------------------------------------------------------ figure
def profiles(R, E, fam, which):
    """synapse-weighted mean layer profile of the input cells of each part: {panel: {part: vector}}"""
    wide = wide_cells(R, fam, which)
    e = E[(E.target == fam) & E.pre.isin(R.index) & ~E.pre.isin(wide)]
    panels = {"medulla, output sites": [f"ho_{b}" for b in range(len(IT.ME_BINS) - 1)],
              "medulla, input sites": [f"hi_{b}" for b in range(len(IT.ME_BINS) - 1)]}
    if fam == "T5":
        panels["lobula, all sites"] = [f"hl_{b}" for b in range(len(IT.LO_BINS) - 1)]
    out = {}
    for name, cols in panels.items():
        out[name] = {}
        for p in PARTS:
            q = e[e.part == p]
            H = R[cols].reindex(q.pre).to_numpy(float)
            w = q.n.to_numpy(float)
            ok = H.sum(axis=1) > 0
            out[name][p] = (H[ok] * w[ok, None]).sum(axis=0) / w[ok].sum() if ok.sum() >= 10 else None
    return out


def figure(run, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig_, axes = plt.subplots(2, 5, figsize=(18, 6.4), sharey=False)
    for i, (which, name) in enumerate(((run, "Aedes"), ("fly", "Drosophila"))):
        j = 0
        for fam in SIDE:
            for panel, byp in data[which][fam].items():
                ax = axes[i, j]
                j += 1
                for p in PARTS:
                    v = byp[p]
                    if v is None:
                        continue
                    x = (np.arange(len(v)) + 0.5) / len(v)
                    ax.plot(x, v, color=COL[p], lw=2, marker="o", ms=4, label=f"{p} of the dendrite")
                ax.set_title(f"{name}: cells feeding {fam}\n{panel}", fontsize=9)
                ax.set_xlabel("depth in the lobula (T5 layer frame)" if panel.startswith("lobula") else "depth in the medulla (0 distal, 1 proximal)")
                ax.set_ylabel("share of the cell's sites")
                ax.set_ylim(bottom=0)
                ax.grid(axis="y", color="0.9", lw=0.6)
                if j == 1:
                    ax.legend(frameon=False, fontsize=8)
    fig_.suptitle("Where the input cells of each dendrite part have their own synapse sites (synapse-weighted mean, wide cells left out)", fontsize=10)
    fig_.tight_layout()
    path = os.path.join(IT.run_dir(run), "input_morph_profiles.png")
    fig_.savefig(path, dpi=130)
    print("written", path)


def main(run):
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    data, tabs = {}, []
    for which in (run, "fly"):
        R, E = load(which)
        if which != "fly":
            kind_table(run, R, E)
        tabs.append(section_b(which, R, E).assign(species="fly" if which == "fly" else "Aedes"))
        section_c(which, R, E)
        if which != "fly":
            section_d(which, R, E)
            section_f(which, R, E)
            section_e(R, E)
            data[which] = {fam: profiles(R, E, fam, which) for fam in SIDE}
        else:
            data[which] = fly_by_type(R)
    out = os.path.join(IT.run_dir(run), "input_morph_pair_auc.tsv")
    pd.concat(tabs).to_csv(out, sep="\t", index=False)
    print("written", out)
    figure(run, data)


if __name__ == "__main__":
    main(sys.argv[1])
