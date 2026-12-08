"""The Aedes side of #5 (typing the cells that feed T4/T5; David 2026-12-07: "Go ahead with the Aedes clustering and
column grid"). The fly-trained classifier does not transfer (hop2_type.py), so the Aedes cells are clustered among
themselves and the clusters are then named by fly signatures. Network-free.

  features RUN   one row per candidate cell (>= 10 synapses onto T4/T5, not a CT1-like giant) with a medulla part of
                 >= MIN_ME sites, from its own synapse sites only: where along the medulla's depth its outputs and its
                 inputs sit (histograms on the column-axis depth, 0 distal .. 1 proximal), how far it reaches, how wide
                 it is across its own long axis, whether it has a lobula / lobula plate / lamina part and at what
                 lobula depth, inputs / (inputs + outputs). NOT used for clustering (kept as independent tests): what
                 it connects to - T4 / T5 share of its outputs, position on the T4 / T5 dendrite, lamina inputs.
                 -> clu_feat.parquet
  cluster RUN    Gaussian mixtures on the shape features (PCA, BIC picks the number), checked by (a) stability under
                 resampling, (b) the tests above, (c) tiling: cells of one columnar type sit one per column, so their
                 nearest same-cluster neighbour is one column spacing away and rarely closer
                 -> clusters.tsv (cell, cluster, anchor), cluster_table.tsv, cluster_exclusion.tsv. The anchor type for
                 the medulla map (aedes_map.py) = the most regular mosaic + clusters that never share its columns
  name RUN       the clusters next to the fly types: nearest types by shape, target and dendrite position, and
                 whether the main lamina source agrees -> cluster_names.tsv
Usage: aedes_cluster.py features|cluster|name RUN [K,K,...]"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402
from t4_input_sort import cell_position  # noqa: E402

MIN_ME = 100
BINS = np.linspace(0, 1, 13)       # 12 depth bins in the medulla
LO_BINS = np.linspace(0, 1, 7)
LS = ["L1", "L2", "L3", "L4", "L5"]


def hist(x, bins):
    h = np.histogram(np.clip(x, 0, 1 - 1e-9), bins)[0].astype(float)
    return h / h.sum() if h.sum() else np.zeros(len(bins) - 1)


def cmd_features(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    C = fr["cells"]
    cand = C[(C.set == "cand") & (C.n_t45.astype(float) < FT.GIANT)]
    S = fr["sites"]
    S = S[S.cell.isin(set(cand.id))]
    n_reg = S.groupby(["cell", "reg"]).size().unstack(fill_value=0)
    for k in ("ME", "LO", "LOP", "LA"):
        if k not in n_reg:
            n_reg[k] = 0
    keep = n_reg.index[n_reg.ME >= MIN_ME]
    print(f"candidates: {len(cand)}; with >= {MIN_ME} medulla sites: {len(keep)}; lobula-only (left for the T5 side): "
          f"{int(((n_reg.ME < MIN_ME) & (n_reg.LO >= MIN_ME)).sum())}")
    me = S[S.cell.isin(keep) & (S.reg == "ME") & S.depth.notna()]
    lo = S[S.cell.isin(keep) & (S.reg == "LO")]
    lo_dep = pd.Series(fr["lo"].depth01(lo[["x", "y", "z"]].to_numpy(float)), index=lo.index) if len(lo) else pd.Series(dtype=float)
    lo = lo.assign(ld=lo_dep)
    lo_by = {c: g for c, g in lo.groupby("cell")}
    F = fr["faces"]["ME"]
    pins, knots = CM.make_pins(me, F, min_sites=MIN_ME)
    pin = pins.set_index("cell")
    conn = fr["conn"]
    conn = conn[conn.cell.isin(keep)]
    tot = conn.groupby(["cell", "dir"]).w.sum().unstack(fill_value=0)

    def share(direction, group, regs):
        c = conn[(conn.dir == direction) & conn.reg.isin(regs)]
        den = c.groupby("cell").w.sum()
        num = c[c.group == group].groupby("cell").w.sum()
        return (num.reindex(den.index).fillna(0) / den).where(den >= 8)

    sp = fr["spos"]
    s4 = cell_position(sp[sp.target == "T4"], min_syn=5)["mean"]
    s5 = cell_position(sp[sp.target == "T5"], min_syn=5)["mean"]
    Ti = fr["t45_in"]
    n4 = Ti[(Ti.post_type == "T4") & (Ti.reg == "ME")].groupby("pre").size()
    n5 = Ti[(Ti.post_type == "T5") & (Ti.reg == "LO")].groupby("pre").size()
    lm = conn[(conn.dir == "in") & conn.reg.isin(["ME", "LA"]) & conn.group.isin(LS)]
    lm = lm.pivot_table(index="cell", columns="group", values="w", aggfunc="sum", fill_value=0).reindex(columns=LS, fill_value=0)
    rows = []
    for c, g in me.groupby("cell"):
        P = g[["x", "y", "z"]].to_numpy(float)
        ctr = P.mean(axis=0)
        w, U = np.linalg.eigh(np.cov((P - ctr).T))
        a = U[:, -1]
        t = (P - ctr) @ a
        latv = (P - ctr) - np.outer(t, a)
        ld = np.linalg.norm(latv, axis=1)
        dep = g.depth.to_numpy(float)
        o, i = dep[(g.kind == "out").to_numpy()], dep[(g.kind == "in").to_numpy()]
        q = np.percentile(dep, [5, 25, 50, 75, 95])
        r = dict(cell=c, n_me=len(g), n_out=len(o), n_in=len(i), r_io=len(i) / len(g),
                 d05=q[0], d25=q[1], d50=q[2], d75=q[3], d95=q[4], span=q[4] - q[0],
                 mo=float(np.median(o)) if len(o) >= 8 else np.nan, mi=float(np.median(i)) if len(i) >= 8 else np.nan,
                 len_um=float(np.subtract(*np.percentile(t, [95, 5]))), lat_um=float(np.sqrt(w[0] + w[1])),
                 lat_med=float(np.median(ld)), lat_p90=float(np.percentile(ld, 90)),
                 elong=float(np.sqrt(w[2] / (w[0] + w[1] + 1e-9))),
                 n_lo=int(n_reg.LO.get(c, 0)), n_lop=int(n_reg.LOP.get(c, 0)), n_la=int(n_reg.LA.get(c, 0)))
        # lateral spread per depth third (distal / middle / proximal): arbors differ in where they widen
        for nm, lo_, hi_ in (("lat_d", 0.0, 0.34), ("lat_m", 0.34, 0.67), ("lat_p", 0.67, 1.01)):
            m = (dep >= lo_) & (dep < hi_)
            r[nm] = float(np.sqrt((ld[m] ** 2).mean())) if m.sum() >= 8 else np.nan
        for b, v in enumerate(hist(o, BINS)):
            r[f"ho_{b}"] = v
        for b, v in enumerate(hist(i, BINS)):
            r[f"hi_{b}"] = v
        gl = lo_by.get(c)
        if gl is not None and len(gl) >= 20:
            x = gl.ld.to_numpy(float)
            for b, v in enumerate(hist(x, LO_BINS)):
                r[f"hl_{b}"] = v
            r["lo_med"] = float(np.median(x))
            r["lo_r_io"] = float((gl.kind == "in").mean())
        if c in pin.index:
            r["rx"], r["ry"], r["rz"] = pin.loc[c, ["rx", "ry", "rz"]]
        rows.append(r)
    R = pd.DataFrame(rows).set_index("cell")
    R["out_T4"] = share("out", "T4", ["ME"]).reindex(R.index)
    R["out_T5"] = share("out", "T5", ["LO"]).reindex(R.index)
    R["in_T45"] = (share("in", "T4", ["ME", "LO", "LOP"]).fillna(0) + share("in", "T5", ["ME", "LO", "LOP"]).fillna(0)).reindex(R.index)
    R["s_T4"], R["s_T5"] = s4.reindex(R.index), s5.reindex(R.index)
    R["n_T4"], R["n_T5"] = n4.reindex(R.index).fillna(0), n5.reindex(R.index).fillna(0)
    R["n_lmc"] = lm.sum(axis=1).reindex(R.index).fillna(0)
    for k in LS:
        R[f"in_{k}"] = (lm[k] / lm.sum(axis=1)).where(lm.sum(axis=1) >= 5).reindex(R.index)
    lab = C.set_index("id")
    R["label"], R["status"] = lab.label.reindex(R.index), lab.status.reindex(R.index)
    R.reset_index().to_parquet(os.path.join(d, "clu_feat.parquet"), index=False)
    print(f"written clu_feat.parquet: {len(R)} cells; with a pin at depth 0.5: {int(R.rx.notna().sum())}")
    pd.set_option("display.width", 250)
    print(R[["n_me", "r_io", "d05", "d50", "d95", "span", "len_um", "lat_um", "lat_med", "elong", "n_lo", "n_lop", "n_la",
             "out_T4", "out_T5", "s_T4", "n_T4", "n_T5", "n_lmc"]].describe(percentiles=[.1, .25, .5, .75, .9]).round(2).T.to_string())
    print("sheet labels among them:", R.label.replace("", np.nan).dropna().value_counts().head(25).to_dict())


def design(R):
    """the clustering matrix: shape only. Blocks are scaled so that each carries a comparable weight: depth
    histograms as square roots (Hellinger), scalars as robust z-scores."""
    def rz(x, w=1.0):
        x = np.asarray(x, float)
        med = np.nanmedian(x)
        s = 1.4826 * np.nanmedian(np.abs(x - med)) + 1e-9
        return w * np.clip(np.nan_to_num((x - med) / s, nan=0.0), -4, 4)
    ho = np.sqrt(R[[f"ho_{b}" for b in range(len(BINS) - 1)]].to_numpy(float))
    hi = np.sqrt(R[[f"hi_{b}" for b in range(len(BINS) - 1)]].to_numpy(float))
    f_lo = (R.n_lo / (R.n_me + R.n_lo + R.n_lop)).to_numpy(float)
    f_lop = (R.n_lop / (R.n_me + R.n_lo + R.n_lop)).to_numpy(float)
    f_la = (R.n_la / (R.n_me + R.n_la)).to_numpy(float)
    hl = np.sqrt(R[[f"hl_{b}" for b in range(len(LO_BINS) - 1)]].fillna(0).to_numpy(float)) if "hl_0" in R else np.zeros((len(R), 0))
    sc = np.c_[rz(R.d05), rz(R.d95), rz(R.d50), rz(np.log(R.lat_med)), rz(np.log(R.lat_p90)), rz(R.r_io),
               rz(np.log(R.len_um))]
    X = np.c_[2.0 * ho, 2.0 * hi, 0.5 * sc, 3.0 * np.sqrt(f_lo), 3.0 * np.sqrt(f_lop), 3.0 * np.sqrt(f_la), 1.5 * hl]
    return X


def tiling(P, min_n=15):
    """nearest same-group neighbour distances of pin points P [n, 3]: (median, regularity = mean / sd, share closer
    than half the median). A one-per-column mosaic: regularity well above the ~1.9 of scattered points, few close
    pairs."""
    from scipy.spatial import cKDTree
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) < min_n:
        return np.nan, np.nan, np.nan
    dd = cKDTree(P).query(P, k=2)[0][:, 1]
    med = float(np.median(dd))
    return med, float(dd.mean() / (dd.std() + 1e-9)), float((dd < 0.5 * med).mean())


def cluster_table(R, lab):
    rows = []
    for k in sorted(set(lab)):
        g = R[lab == k]
        med, reg, close = tiling(g[["rx", "ry", "rz"]].to_numpy(float))
        hl = g[g.n_lmc >= 5]
        top = hl[[f"in_{x}" for x in LS]].mean() if len(hl) >= 3 else None
        ho = g[[f"ho_{b}" for b in range(len(BINS) - 1)]].mean().to_numpy()
        hi = g[[f"hi_{b}" for b in range(len(BINS) - 1)]].mean().to_numpy()
        rows.append(dict(
            cluster=k, cells=len(g), sites=g.n_me.median(), d05=g.d05.median(), d95=g.d95.median(),
            out_peak=float(BINS[np.argmax(ho)] + 0.04), in_peak=float(BINS[np.argmax(hi)] + 0.04),
            lat=g.lat_med.median(), r_io=g.r_io.median(), LO=float((g.n_lo >= 50).mean()),
            lo_dep=g.lo_med.median() if "lo_med" in g else np.nan, LOP=float((g.n_lop >= 30).mean()),
            LA=float((g.n_la >= 20).mean()), syn_T4=int(g.n_T4.sum()), syn_T5=int(g.n_T5.sum()),
            out_T4=g.out_T4.median(), out_T5=g.out_T5.median(), s_T4=g.s_T4.median(), s_T5=g.s_T5.median(),
            lmc_n=len(hl), **({x: float(top[f"in_{x}"]) for x in LS} if top is not None else {}),
            nn_um=med, regularity=reg, close_pairs=close))
    return pd.DataFrame(rows)


def cmd_cluster(run):
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture
    d = run_dir(run)
    R = pd.read_parquet(os.path.join(d, "clu_feat.parquet")).set_index("cell")
    X = design(R)
    pca = PCA(n_components=min(14, X.shape[1]), random_state=0).fit(X)
    Z = pca.transform(X)
    print(f"{len(R)} cells, {X.shape[1]} shape features -> {Z.shape[1]} components holding "
          f"{pca.explained_variance_ratio_.sum():.0%} of the variance")
    ks = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(4, 31, 2))
    bic = {}
    for k in ks:
        bic[k] = GaussianMixture(k, covariance_type="full", n_init=3, random_state=0, reg_covar=1e-4).fit(Z).bic(Z)
    best = min(bic, key=bic.get)
    print("BIC by number of clusters:", {k: int(v) for k, v in bic.items()}, "-> best", best)
    m = GaussianMixture(best, covariance_type="full", n_init=8, random_state=0, reg_covar=1e-4).fit(Z)
    lab = m.predict(Z)
    post = m.predict_proba(Z).max(axis=1)
    rng = np.random.default_rng(0)
    ari = []
    for s in range(6):
        idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        m2 = GaussianMixture(best, covariance_type="full", n_init=3, random_state=s + 1, reg_covar=1e-4).fit(Z[idx])
        ari.append(adjusted_rand_score(lab, m2.predict(Z)))
    print(f"stability: adjusted Rand index of the labels against 6 refits on 80% of the cells: median {np.median(ari):.2f} "
          f"(range {min(ari):.2f}-{max(ari):.2f}); cells with membership probability >= 0.9: {(post >= 0.9).mean():.0%}")
    # order the clusters by size, name them c01 ...
    order = pd.Series(lab).value_counts().index.tolist()
    name = {k: f"c{n + 1:02d}" for n, k in enumerate(order)}
    labn = np.array([name[k] for k in lab])
    T = cluster_table(R, labn)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    print(T.round(2).to_string(index=False))
    # ---- which clusters are ONE cell type? Cells of one columnar type never share a column: among all pairs of
    # pins closer than CLOSE of a column spacing, pairs inside one type are missing. Ratio = observed / expected if
    # cluster labels were dealt at random over the cells (so ~1 = unrelated, > 1 = found in the same columns,
    # ~0 = never in the same column = the same type, or two halves of it).
    ex, spacing = exclusion(R, labn)
    print(f"\ncolumn-sharing ratio (pins < {CLOSE} x {spacing:.2f} um apart; observed / expected at random); "
          f"diagonal = inside the cluster:")
    print(ex.round(2).to_string())
    Tt = T.set_index("cluster")
    ok = Tt[(Tt.cells >= 100) & (np.diag(ex.loc[Tt.index, Tt.index]) <= 0.1)]
    seed = ok.regularity.idxmax()
    anchors = [seed]
    for k in Tt.index:
        if k != seed and ex.loc[seed, k] <= 0.25 and (Tt.LO[k] >= 0.5) == (Tt.LO[seed] >= 0.5) \
                and abs(Tt.out_peak[k] - Tt.out_peak[seed]) <= 0.2 and abs(Tt.in_peak[k] - Tt.in_peak[seed]) <= 0.2:
            anchors.append(k)
    g = R[np.isin(labn, anchors)]
    med, reg, close = tiling(g[["rx", "ry", "rz"]].to_numpy(float))
    print(f"anchor type: {seed} (the most regular mosaic) + clusters that never share its columns and have its depth "
          f"profile: {anchors[1:]} -> {len(g)} cells, nearest neighbour {med:.2f} um, regularity {reg:.2f}, close pairs "
          f"{close:.1%}")
    pd.DataFrame({"cell": R.index, "cluster": labn, "p": post, "anchor": np.isin(labn, anchors)}).to_csv(
        os.path.join(d, "clusters.tsv"), sep="\t", index=False)
    T.to_csv(os.path.join(d, "cluster_table.tsv"), sep="\t", index=False)
    ex.to_csv(os.path.join(d, "cluster_exclusion.tsv"), sep="\t")
    np.save(os.path.join(d, "clusters_Z.npy"), Z)


CLOSE = 0.45


def exclusion(R, lab):
    """(ratio matrix observed / expected of close pin pairs by cluster pair, the column spacing used). Spacing = the
    nearest-neighbour distance inside the most regular cluster."""
    from scipy.spatial import cKDTree
    ok = R.rx.notna().to_numpy()
    P, cl = R.loc[ok, ["rx", "ry", "rz"]].to_numpy(float), np.asarray(lab)[ok]
    best = (0, None)
    for k in sorted(set(cl)):
        med, reg, _ = tiling(P[cl == k], min_n=100)
        if np.isfinite(reg) and reg > best[0]:
            best = (reg, med)
    spacing = best[1]
    pairs = cKDTree(P).query_pairs(CLOSE * spacing, output_type="ndarray")
    names = sorted(set(cl))
    n = pd.Series(cl).value_counts().reindex(names).to_numpy(float)
    N, M = len(cl), len(pairs)
    obs = pd.DataFrame(0.0, index=names, columns=names)
    for a, b in zip(cl[pairs[:, 0]], cl[pairs[:, 1]]):
        obs.loc[a, b] += 1
        if a != b:
            obs.loc[b, a] += 1
    exp = M * 2 * np.outer(n, n) / (N * (N - 1))
    exp[np.diag_indices(len(names))] = M * n * (n - 1) / (N * (N - 1))
    return obs / np.maximum(exp, 1e-9), spacing


FLY_TYPES = ["Mi1", "Tm3", "Mi4", "Mi9", "C3", "Tm1", "Tm2", "Tm4", "Tm9", "TmY15", "Mi10"]
FLY_LAMINA = {"Mi1": "L1", "Tm3": "L1", "C3": "L1", "Mi4": "L5", "Mi9": "L3", "Tm9": "L3", "Tm1": "L2", "Tm2": "L2", "Tm4": "L2"}


def cmd_name(run):
    """name the clusters by fly signatures: for each cluster the fly types nearest in (has a lobula part, medulla
    depth of outputs and of inputs on the fly's scale, main target T4 or T5, position on that dendrite), then the
    independent check: is its main lamina source the one the fly type has?"""
    import json
    d = run_dir(run)
    R = pd.read_parquet(os.path.join(d, "clu_feat.parquet")).set_index("cell")
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t").set_index("cell")
    R["cl"] = K.cluster.reindex(R.index)
    xp, fp = json.load(open(os.path.join(d, "warp.json")))["ME"]
    Ff = pd.read_parquet(os.path.join(d, "feat_fly.parquet"))
    Ff = Ff[(Ff.view == "full") & Ff.label.isin(FLY_TYPES)]
    fly = Ff.groupby("label").agg(LO=("fo_LO", lambda x: float((x.fillna(0) > 0.05).mean())), mo=("mo_ME", "median"),
                                  mi=("mi_ME", "median"), s_T4=("s_T4", "median"), s_T5=("s_T5", "median"),
                                  out_T4=("out_T4_ME", "median"), out_T5=("out_T5_LO", "median"), n=("cell", "size"))
    fly["target"] = np.where(fly.out_T5.fillna(0) > fly.out_T4.fillna(0), "T5", "T4")
    print("fly reference (medians per type; depth 0 = distal face, T4 layer ~0.96; s = position on the dendrite, 0 base, 1 tips):")
    print(fly.round(2).to_string())
    rows = []
    for k, g in R.groupby("cl"):
        mo, mi = np.interp(g.mo.median(), xp, fp), np.interp(g.mi.median(), xp, fp)
        lo = float((g.n_lo >= 50).mean())
        target = "T5" if g.n_T5.sum() > g.n_T4.sum() else "T4"
        s = g.s_T5.median() if target == "T5" else g.s_T4.median()
        sc = {}
        for t, f in fly.iterrows():
            fs = f.s_T5 if target == "T5" else f.s_T4
            sc[t] = (2.0 * abs(lo - f.LO) + abs(mo - f.mo) / 0.15 + abs(mi - f.mi) / 0.15 + 2.0 * (target != f.target)
                     + (abs(s - fs) / 0.3 if np.isfinite(s) and np.isfinite(fs) else 1.0))
        top = sorted(sc, key=sc.get)[:3]
        hl = g[g.n_lmc >= 5]
        lam = hl[[f"in_{x}" for x in LS]].mean() if len(hl) >= 5 else None
        main = lam.idxmax()[3:] if lam is not None else ""
        rows.append(dict(cluster=k, cells=len(g), parts="ME + LO" if lo >= 0.5 else "ME only", out_depth=mo, in_depth=mi,
                         target=target, syn_per_cell=float((g.n_T5 if target == "T5" else g.n_T4).median()), position=s,
                         nearest_fly=", ".join(f"{t} ({sc[t]:.1f})" for t in top), lamina_cells=len(hl), main_lamina=main,
                         lamina_share=float(lam.max()) if lam is not None else np.nan,
                         fly_lamina=FLY_LAMINA.get(top[0], ""), lamina_agrees="" if not main else ("yes" if main == FLY_LAMINA.get(top[0]) else "no")))
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 320)
    print("\nAedes clusters (out / in depth on the fly's scale; nearest fly types with their mismatch score, lower = "
          "nearer; main lamina source among labeled L1-L5 inputs):")
    print(T.round(2).to_string(index=False))
    T.to_csv(os.path.join(d, "cluster_names.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    {"features": cmd_features, "cluster": cmd_cluster, "name": cmd_name}[sys.argv[1]](sys.argv[2])
