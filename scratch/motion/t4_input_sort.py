"""#3 of the motion-literature plan (David 2026-12-07: "work on #3 sorting"): sort the cells that feed T4 into
Mi9-like / Mi1-like / Mi4-like groups by WHERE on the T4 dendrite their synapses sit, then test the sort with an
independent measure, their lamina inputs. Network-free.

Fly facts used (Takemura 2017, 10.7554/eLife.24394; Shinomiya 2019, 10.7554/eLife.40025; our 2026-11-24 fly check):
along a T4 dendrite's branch axis (0 = base, 1 = tips) Mi9 sits toward the tips (~0.65), Mi1 and Tm3 in the middle
(~0.24), Mi4, C3 and CT1 at the base (~-0.05); Mi9 listens to L3, Mi1 and Tm3 to L1, Mi4 to L5, C3 to L1 (and L2...).

  1. calibration on the fly (same code): per input cell its mean dendrite position over all its synapses onto the
     sampled T4; how well tip / middle / base cuts (the midpoints between the fly type means) recover Mi9 / Mi1+Tm3 /
     Mi4+C3; each group's lamina inputs
  2. Aedes: every cell with >= MIN_T4 synapses onto T4 dendrites that carry an axis (not the CT1-like giants): mean
     position, group by the fly's cuts; is the distribution of positions multi-modal (Gaussian mixtures, BIC)?
  3. the test: lamina inputs per group (cells with >= MIN_LMC synapses from labeled L1-L5; the labels cover the part
     of the eye where photoreceptors were traced), next to the fly's; chi-square of group x main lamina source
  4. inside the groups: with / without a lobula part (Tm3-like vs Mi1-like), reach into the distal medulla, lateral
     spread across the cell's own axis, cells per group
Writes figures/motion/<run>/t4_input_sort.tsv (one row per cell) and t4_input_sort_summary.tsv.
Usage: t4_input_sort.py RUN"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402

MIN_T4, MIN_LMC = 10, 5
LS = ["L1", "L2", "L3", "L4", "L5"]
FLY_GROUP = {"Mi9": "tip", "Mi1": "middle", "Tm3": "middle", "Mi4": "base", "C3": "base"}
ORDER = ["tip", "middle", "base"]


def cell_position(sp, min_pair=3, min_syn=MIN_T4):
    """per input cell: its position on the T4 dendrite = the median over the dendrites it contacts with >= min_pair
    synapses of its mean position there (s clipped to -1 .. 2: a stray synapse far off the axis must not move a
    cell); n dendrites, n synapses. Cells with fewer than min_syn placed synapses are left out."""
    sp = sp.assign(s=sp.s.clip(-1, 2))
    pair = sp.groupby(["cell", "post"]).s.agg(["mean", "size"]).reset_index()
    pair = pair[pair["size"] >= min_pair]
    g = pair.groupby("cell").agg(mean=("mean", "median"), n_den=("post", "size"), size=("size", "sum"))
    return g[g["size"] >= min_syn]


def lmc_shares(conn, cells, min_lmc):
    c = conn[(conn.dir == "in") & conn.reg.isin(["ME", "LA"]) & conn.group.isin(LS) & conn.cell.isin(cells)]
    T = c.pivot_table(index="cell", columns="group", values="w", aggfunc="sum", fill_value=0).reindex(columns=LS, fill_value=0)
    T = T[T.sum(axis=1) >= min_lmc]
    return T.div(T.sum(axis=1), axis=0), T.sum(axis=1)


def lamina_table(G, sh, label):
    rows = []
    for g in ORDER:
        ids = [c for c in G.index[G.group == g] if c in sh.index]
        if len(ids) < 3:
            rows.append(dict(species=label, group=g, cells_with_lamina_labels=len(ids)))
            continue
        s = sh.loc[ids]
        top = s.idxmax(axis=1).value_counts()
        rows.append(dict(species=label, group=g, cells_with_lamina_labels=len(ids), **{k: float(s[k].mean()) for k in LS},
                         main_source=f"{top.index[0]} ({top.iloc[0] / len(ids):.0%} of cells)"))
    return pd.DataFrame(rows)


def chi2(G, sh):
    from scipy.stats import chi2_contingency
    ids = [c for c in G.index if c in sh.index and G.group[c] in ORDER]
    if len(ids) < 20:
        return None
    tab = pd.crosstab(G.group[ids].to_numpy(), sh.loc[ids].idxmax(axis=1).to_numpy())
    tab = tab.loc[:, tab.sum() >= 3]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return None
    c, p, dof, _ = chi2_contingency(tab)
    v = np.sqrt(c / (tab.to_numpy().sum() * (min(tab.shape) - 1)))
    return tab, p, v


def main():
    run = sys.argv[1]
    d = run_dir(run)
    # ---- 1. fly calibration
    fl = FT.load_fly()
    lab = dict(zip(fl["cells"].id, fl["cells"].label))
    fsp = pd.read_parquet(os.path.join(FT.fig("t4t5"), "fly_input_positions.parquet"))
    fsp = fsp[(fsp.axis == "branch") & fsp.type.str.startswith("T4")]
    ftype = dict(zip(fsp.pre, fsp.pre_type))
    g = cell_position(pd.DataFrame({"cell": fsp.pre.to_numpy(), "post": fsp.cell.to_numpy(), "s": fsp.s.to_numpy()}),
                      min_syn=5)
    g["type"] = [ftype.get(c, "") for c in g.index]
    F = g[g.type.isin(FLY_GROUP)].copy()
    means = F.groupby("type")["mean"].agg(["median", "size"])
    print("1. fly: mean position on the T4 dendrite per input cell (median over cells of a type, n cells)")
    print("   " + "; ".join(f"{t} {r['median']:.2f} (n {int(r['size'])})" for t, r in means.iterrows()))
    gm = F.assign(grp=F.type.map(FLY_GROUP)).groupby("grp")["mean"].median()
    cut_bm, cut_mt = 0.5 * (gm["base"] + gm["middle"]), 0.5 * (gm["middle"] + gm["tip"])
    F["group"] = np.where(F["mean"] >= cut_mt, "tip", np.where(F["mean"] >= cut_bm, "middle", "base"))
    acc = (F.group == F.type.map(FLY_GROUP)).mean()
    print(f"   cuts: base | {cut_bm:.2f} | middle | {cut_mt:.2f} | tip -> fly cells put in their own group: {acc:.0%} "
          f"({pd.crosstab(F.type, F.group).to_dict()})")
    sh_f, _ = lmc_shares(fl["conn"], set(fl["cells"].id), 20)
    Lf = lamina_table(F, sh_f, "fly")
    rows = []
    for t_ in ("Mi9", "Mi1", "Tm3", "Mi4", "C3"):
        s = sh_f[[lab.get(c) == t_ for c in sh_f.index]]
        if len(s):
            rows.append(dict(fly_type=t_, cells=len(s), **{k: float(s[k].mean()) for k in LS}))
    print("   fly lamina inputs by true type (share of labeled-LMC input):")
    print("   " + pd.DataFrame(rows).round(2).to_string(index=False).replace("\n", "\n   "))
    # ---- 2. Aedes
    import json
    warps = {k: (np.array(v[0]), np.array(v[1])) for k, v in json.load(open(os.path.join(d, "warp.json"))).items()}
    ae = FT.apply_warp(FT.load_aedes(run), warps)
    C = ae["cells"].set_index("id")
    sp = ae["spos"][ae["spos"].target == "T4"]
    g = cell_position(sp)
    n_t45 = C.n_t45.reindex(g.index)
    giants = set(g.index[(n_t45 >= FT.GIANT).fillna(False)])
    t45 = set(C.index[C.set.isin(["T4", "T5"])])
    A = g[~g.index.isin(giants | t45)].copy()
    print(f"\n2. Aedes: {len(A)} cells with >= {MIN_T4} synapses onto T4 dendrites that carry an axis "
          f"({int(A['size'].sum())} synapses; {len(giants)} CT1-like giants and T4/T5 themselves left out)")
    A["group"] = np.where(A["mean"] >= cut_mt, "tip", np.where(A["mean"] >= cut_bm, "middle", "base"))
    print(f"   position deciles: {A['mean'].quantile(np.arange(0.1, 1, 0.1)).round(2).tolist()}")
    print(f"   by the fly's cuts: {A.group.value_counts().reindex(ORDER).to_dict()}; synapses onto T4: "
          f"{A.groupby('group')['size'].sum().reindex(ORDER).to_dict()}")
    from sklearn.mixture import GaussianMixture
    x = A[["mean"]].to_numpy()
    bic = {k: GaussianMixture(k, n_init=5, random_state=0).fit(x).bic(x) for k in (1, 2, 3, 4)}
    best = min(bic, key=bic.get)
    m = GaussianMixture(best, n_init=5, random_state=0).fit(x)
    print(f"   mixtures of the positions: BIC {dict((k, round(v)) for k, v in bic.items())} -> best k = {best}; component "
          f"means {np.sort(m.means_.ravel()).round(2).tolist()}, weights {m.weights_[np.argsort(m.means_.ravel())].round(2).tolist()}")
    xf = F[["mean"]].to_numpy()
    bicf = {k: GaussianMixture(k, n_init=5, random_state=0).fit(xf).bic(xf) for k in (1, 2, 3, 4)}
    print(f"   (fly, same test on Mi9 / Mi1 / Tm3 / Mi4 / C3 cells: best k = {min(bicf, key=bicf.get)})")
    # ---- 3. the test: lamina inputs
    sh_a, n_l = lmc_shares(ae["conn"], set(A.index), MIN_LMC)
    La = lamina_table(A, sh_a, "Aedes")
    print(f"\n3. lamina inputs per position group (the sort did not use them); Aedes cells with labeled lamina input: "
          f"{len(sh_a)} of {len(A)}")
    T = pd.concat([Lf, La])
    print(T.round(2).to_string(index=False))
    for name, G, sh in (("fly", F, sh_f), ("Aedes", A, sh_a)):
        r = chi2(G, sh)
        if r:
            tab, p, v = r
            print(f"   {name}: group x main lamina source, chi-square p = {p:.2g}, Cramer's V = {v:.2f}")
            print("   " + tab.to_string().replace("\n", "\n   "))
    # ---- 4. inside the groups: shape
    S = ae["sites"]
    S = S[S.cell.isin(A.index)]
    me = S[S.reg == "ME"]
    q = me.groupby("cell").depth.quantile([0.05, 0.95]).unstack()
    A["d05"], A["d95"] = q[0.05].reindex(A.index), q[0.95].reindex(A.index)
    n_lo = S[S.reg == "LO"].groupby("cell").size().reindex(A.index).fillna(0)
    n_la = S[(S.reg == "LA") & (S.kind == "out")].groupby("cell").size().reindex(A.index).fillna(0)
    A["lo_sites"], A["la_out"] = n_lo, n_la
    lat = {}
    for c, h in me.groupby("cell"):
        if len(h) >= 20:
            P = h[["x", "y", "z"]].to_numpy(float)
            w = np.linalg.eigvalsh(np.cov((P - P.mean(0)).T))
            lat[c] = float(np.sqrt(w[0] + w[1]))
    A["lat_um"] = pd.Series(lat).reindex(A.index)
    A["n_sites"] = S.groupby("cell").size().reindex(A.index)
    A["reaches_distal"] = A.d05 <= 0.3
    for k in LS:
        A[k] = sh_a[k].reindex(A.index)
    rows = []
    for gname in ORDER:
        h = A[A.group == gname]
        rows.append(dict(group=gname, cells=len(h), syn_onto_T4=int(h["size"].sum()), position=h["mean"].median(),
                         with_lobula_part=f"{(h.lo_sites >= 10).mean():.0%}", lamina_outputs=f"{(h.la_out >= 5).mean():.0%}",
                         reach_distal_medulla=f"{h.reaches_distal.mean():.0%}", d05=h.d05.median(), d95=h.d95.median(),
                         lateral_um=h.lat_um.median(), sites=h.n_sites.median()))
    R = pd.DataFrame(rows)
    print("\n4. the Aedes groups (depth on the fly's scale: 0 = distal face, ~0.96 = T4 layer; lateral = spread across "
          "the cell's own long axis)")
    print(R.round(2).to_string(index=False))
    A.index.name = "cell"
    A.rename(columns={"mean": "s_T4", "n_den": "n_T4_dendrites", "size": "n_syn_T4"}).reset_index().to_csv(
        os.path.join(d, "t4_input_sort.tsv"), sep="\t", index=False)
    pd.concat([T.assign(table="lamina inputs"), R.assign(table="groups")]).to_csv(
        os.path.join(d, "t4_input_sort_summary.tsv"), sep="\t", index=False)
    print(f"\nwritten {d}/t4_input_sort.tsv ({len(A)} cells), t4_input_sort_summary.tsv")


if __name__ == "__main__":
    main()
