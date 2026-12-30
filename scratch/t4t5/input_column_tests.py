"""Do the big T4 / T5 input groups hold one cell type per column, or several?

usage:  input_column_tests.py RUN        (Aedes run folder, e.g. 20261230; the fly control always runs first)

Idea: cells of ONE columnar type never sit in the same column. So
  (1) inside a one-type group, pairs of cells closer than half a column spacing are missing (ratio observed /
      expected ~ 0), and the group holds at most ~1 cell per column;
  (2) if a group holds several types, the two cells of a close pair are different types: whatever separates the
      members of close pairs, and not the members of neighbouring pairs, is the type difference (pair_split).
Positions = each cell's pin: its medulla arbor line read at depth 0.5 (faab.columns.make_pins).

Fly control (male optic lobe, ~890 cells per type with published columns): single types, merged pairs of types, and
the same after dropping 30% of the cells and moving the pins by 0.3 spacings.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "motion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
import input_types as IT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402

warnings.filterwarnings("ignore")
CLOSE = 0.45            # of a column spacing: two pins this close share a column
NEAR = (1.0, 2.5)       # of a column spacing: neighbouring columns (the comparison pairs, same region of the eye)
MIN_PIN = 60            # medulla sites a cell needs for a pin
DISC = 2.5              # of a column spacing: radius of the disc for cells per column
BINS = np.linspace(0, 1, 13)


# ------------------------------------------------------------------ geometry
def nn(P):
    return cKDTree(P).query(P, k=2)[0][:, 1]


def tiling(P):
    """(median nearest-neighbour distance, regularity = mean / sd of it)"""
    d = nn(P)
    return float(np.median(d)), float(d.mean() / (d.std() + 1e-9))


def close_ratio(P, lab, spacing, close=CLOSE):
    """observed / expected number of close pairs for every pair of labels (expected = labels dealt at random over
    the same pins), and the observed counts"""
    lab = np.asarray(lab)
    pairs = cKDTree(P).query_pairs(close * spacing, output_type="ndarray")
    names = sorted(set(lab))
    ix = {k: i for i, k in enumerate(names)}
    n = np.array([(lab == k).sum() for k in names], float)
    N, M = len(lab), len(pairs)
    obs = np.zeros((len(names), len(names)))
    for a, b in zip(lab[pairs[:, 0]], lab[pairs[:, 1]]):
        obs[ix[a], ix[b]] += 1
        if a != b:
            obs[ix[b], ix[a]] += 1
    exp = M * 2 * np.outer(n, n) / (N * (N - 1))
    exp[np.diag_indices(len(names))] = M * n * (n - 1) / (N * (N - 1))
    return (pd.DataFrame(obs / np.maximum(exp, 1e-9), index=names, columns=names),
            pd.DataFrame(obs, index=names, columns=names))


def per_column(P, spacing, disc=DISC):
    """cells per column around every cell: same-group pins inside a disc / columns in the disc (hexagonal lattice).
    Holes in the proofreading and the edge of the map pull it down, so read the upper quartile."""
    cnt = np.array([len(x) for x in cKDTree(P).query_ball_point(P, disc * spacing)], float)
    cols = np.pi * disc ** 2 / (np.sqrt(3) / 2)
    return cnt / cols


def within_ratio(P, spacing, pool, close=CLOSE):
    """close pairs inside the set P against the same number of pins drawn at random from the pool (all pins): ~0 = a
    one-per-column mosaic, ~1 = placed like any other cells"""
    obs = len(cKDTree(P).query_pairs(close * spacing))
    rng = np.random.default_rng(0)
    ex = [len(cKDTree(pool[rng.choice(len(pool), len(P), replace=False)]).query_pairs(close * spacing)) for _ in range(30)]
    return obs / max(np.mean(ex), 1e-9), obs


# ------------------------------------------------------------------ what separates the two cells of a column
def pair_split(P, Z, spacing, names=None, raw=None, seed=0, verbose=True, tag=""):
    """P pins, Z features [n, k] of one group. Returns dict(labels 0 / 1, x projection, stats).
    close pairs = two cells in one column (necessarily different types if the types are columnar); near pairs = cells
    in neighbouring columns (a mix of same-type and different-type pairs from the same region)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import roc_auc_score
    tr = cKDTree(P)
    cp = tr.query_pairs(CLOSE * spacing, output_type="ndarray")
    far = tr.query_pairs(NEAR[1] * spacing, output_type="ndarray")
    dfar = np.linalg.norm(P[far[:, 0]] - P[far[:, 1]], axis=1)
    npair = far[dfar >= NEAR[0] * spacing]
    out = dict(n=len(P), close_pairs=len(cp), near_pairs=len(npair))
    if len(cp) < 30 or len(npair) < 30:
        if verbose:
            print(f"  {tag}: {len(cp)} close pairs: too few to look for a difference")
        return out
    Zs = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-9)
    Dc, Dn = Zs[cp[:, 0]] - Zs[cp[:, 1]], Zs[npair[:, 0]] - Zs[npair[:, 1]]
    lc, ln = np.linalg.norm(Dc, axis=1), np.linalg.norm(Dn, axis=1)
    # (a) are the two cells of a column more different than two neighbours?  AUC 0.5 = no
    out["auc_all"] = float(roc_auc_score(np.r_[np.ones(len(lc)), np.zeros(len(ln))], np.r_[lc, ln]))

    def direction(dc, dn):
        Sc = dc.T @ dc / len(dc)
        Sn = dn.T @ dn / len(dn) + 0.1 * np.eye(dn.shape[1])
        w, V = np.linalg.eig(np.linalg.solve(Sn, Sc))
        v = np.real(V[:, np.argmax(np.real(w))])
        return v / np.linalg.norm(v)

    # (b) the direction along which close pairs differ most relative to near pairs, cross-validated over cells:
    # fit on the pairs among 4/5 of the cells, score the pairs among the held-out 1/5
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 5, len(P))
    sc_c, sc_n = [], []
    for f in range(5):
        trc = (fold[cp[:, 0]] != f) & (fold[cp[:, 1]] != f)
        tec = (fold[cp[:, 0]] == f) | (fold[cp[:, 1]] == f)
        trn = (fold[npair[:, 0]] != f) & (fold[npair[:, 1]] != f)
        ten = (fold[npair[:, 0]] == f) | (fold[npair[:, 1]] == f)
        if trc.sum() < 15 or tec.sum() < 3:
            continue
        v = direction(Dc[trc], Dn[trn])
        sc_c.append(np.abs(Dc[tec] @ v))
        sc_n.append(np.abs(Dn[ten] @ v))
    sc_c, sc_n = np.concatenate(sc_c), np.concatenate(sc_n)
    out["auc_dir_cv"] = float(roc_auc_score(np.r_[np.ones(len(sc_c)), np.zeros(len(sc_n))], np.r_[sc_c, sc_n]))
    v = direction(Dc, Dn)
    x = Zs @ v
    km = KMeans(2, n_init=10, random_state=0).fit(x[:, None])
    lab = km.labels_
    if km.cluster_centers_[0, 0] > km.cluster_centers_[1, 0]:
        lab = 1 - lab
    out.update(x=x, lab=lab, sizes=(int((lab == 0).sum()), int((lab == 1).sum())))
    # (c) do the two halves tile better than random halves of the same sizes?  close pairs left inside the halves /
    # the same after dealing the labels at random (1 = no better, 0 = each half is a clean mosaic)
    inside = int((lab[cp[:, 0]] == lab[cp[:, 1]]).sum())
    rnd = []
    for _ in range(200):
        s = rng.permutation(lab)
        rnd.append((s[cp[:, 0]] == s[cp[:, 1]]).sum())
    out["inside"] = inside
    out["inside_ratio"] = float(inside / max(np.mean(rnd), 1e-9))
    out["inside_p"] = float((np.array(rnd) <= inside).mean())
    # near pairs: how often are two neighbours in the same half (a regional split puts neighbours together)
    same_n = float((lab[npair[:, 0]] == lab[npair[:, 1]]).mean())
    p0 = (lab == 0).mean()
    out["near_same"] = same_n
    out["near_same_chance"] = float(p0 ** 2 + (1 - p0) ** 2)
    if raw is not None:
        cc = raw.apply(lambda c: np.corrcoef(np.nan_to_num(c.to_numpy(float), nan=np.nanmedian(c)), x)[0, 1])
        out["top"] = cc.reindex(cc.abs().sort_values(ascending=False).index).head(6)
    if verbose:
        print(f"  {tag}: {len(P)} cells, {len(cp)} close pairs, {len(npair)} near pairs. Two cells of one column vs two "
              f"neighbours: more different overall AUC {out['auc_all']:.2f}, along the best direction (held-out cells) "
              f"AUC {out['auc_dir_cv']:.2f}. Split {out['sizes'][0]} + {out['sizes'][1]}: close pairs left inside a half "
              f"{inside} = {out['inside_ratio']:.2f} of chance (p {out['inside_p']:.3f}); neighbours in the same half "
              f"{same_n:.2f} (chance {out['near_same_chance']:.2f})")
        if raw is not None:
            print("      measures that follow the split direction (r):",
                  ", ".join(f"{k} {val:+.2f}" for k, val in out["top"].items()))
    return out


# ------------------------------------------------------------------ fly control
def simple_features(S, F):
    """per cell from its medulla sites only: log count, depth quantiles, 12-bin depth profile"""
    dep = F.depth(S[["x", "y", "z"]].to_numpy(float))[0]
    S = S.assign(dep=dep)
    rows = {}
    for c, g in S.groupby("cell"):
        d = g.dep.to_numpy(float)
        d = d[np.isfinite(d)]
        if len(d) < 10:
            continue
        h = np.histogram(np.clip(d, 0, 0.999), BINS)[0] / len(d)
        rows[c] = np.r_[np.log(len(d)), np.percentile(d, [5, 50, 95]), np.sqrt(h)]
    cols = ["log_n", "d05", "d50", "d95"] + [f"h_{b}" for b in range(len(BINS) - 1)]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols)


def fly():
    d = run_dir("fly")
    C = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    S = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    F = FT.fly_faces()["ME"]
    pins, _ = CM.make_pins(S, F, min_sites=15)
    pins = pins.merge(C.rename(columns={"id": "cell"}), on="cell")
    feat = simple_features(S, F).reindex(pins.cell)
    ok = feat.notna().all(axis=1).to_numpy()
    pins, feat = pins[ok].reset_index(drop=True), feat[ok]
    P = pins[["rx", "ry", "rz"]].to_numpy(float)
    spacing = tiling(P[(pins.type == "Mi1").to_numpy()])[0]
    print(f"\n==== FLY CONTROL: {len(pins)} cells of {pins.type.nunique()} types with pins; column spacing "
          f"(Mi1 nearest neighbour) {spacing:.2f} um")
    R, O = close_ratio(P, pins.type.to_numpy(), spacing)
    rows = []
    for t in sorted(pins.type.unique()):
        m = (pins.type == t).to_numpy()
        med, reg = tiling(P[m])
        pc = per_column(P[m], spacing)
        rows.append(dict(type=t, cells=int(m.sum()), nn_spacings=med / spacing, regularity=reg,
                         per_column_median=np.median(pc), per_column_q75=np.percentile(pc, 75),
                         close_within=R.loc[t, t], close_pairs=int(O.loc[t, t])))
    print("(1) every type alone (close_within = pairs of cells in one column, observed / expected at random):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("    between types: observed / expected close pairs, median off-diagonal "
          f"{np.median(R.to_numpy()[~np.eye(len(R), dtype=bool)]):.2f} (cells of different types DO share columns)")
    print("(2) merged pairs of types, treated as one unknown group; then with 30% of the cells dropped and the pins "
          "moved 0.3 spacings:")
    rng = np.random.default_rng(1)
    res = []
    for a, b in (("Mi1", "Mi1"), ("Tm1", "Tm2"), ("Mi4", "Mi9"), ("Tm9", "Tm20"), ("Mi1", "C3"), ("L1", "L2")):
        for drop, jit in ((0.0, 0.0), (0.3, 0.3)):
            m = pins.type.isin([a, b]).to_numpy()
            keep = m & (rng.random(len(pins)) >= drop)
            Pg = P[keep] + rng.normal(0, jit * spacing / np.sqrt(3), (int(keep.sum()), 3))
            Zg = feat[keep].to_numpy(float)
            true = (pins.type[keep] == b).to_numpy().astype(int)
            wr, nobs = within_ratio(Pg, spacing, P)
            pc = per_column(Pg, spacing)
            r = pair_split(Pg, Zg, spacing, raw=feat[keep], verbose=False)
            row = dict(group=f"{a}+{b}" if a != b else a, dropped=drop, moved=jit, cells=int(keep.sum()),
                       per_column_q75=np.percentile(pc, 75), close_within=wr, close_pairs=nobs)
            if "lab" in r:
                agree = max((r["lab"] == true).mean(), (r["lab"] != true).mean())
                row.update(auc_all=r["auc_all"], auc_dir=r["auc_dir_cv"], inside_ratio=r["inside_ratio"],
                           near_same=r["near_same"], near_chance=r["near_same_chance"], split_matches_types=agree)
            res.append(row)
    print(pd.DataFrame(res).round(2).to_string(index=False))
    return spacing


# ------------------------------------------------------------------ Aedes
def aedes(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    G = pd.read_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t")
    R = pd.read_parquet(os.path.join(d, "input_types_feat.parquet")).set_index("cell")
    grp = dict(zip(G.cell, G.group))
    S = fr["sites"]
    me = S[(S.reg == "ME") & S.cell.isin(set(G.cell))]
    F = fr["faces"]["ME"]
    pins, _ = CM.make_pins(me, F, min_sites=MIN_PIN)
    pins["group"] = pins.cell.map(grp)
    pins = pins[pins.cell.isin(R.index)].reset_index(drop=True)
    P = pins[["rx", "ry", "rz"]].to_numpy(float)
    print(f"\n==== AEDES run {run}: {len(pins)} grouped cells with a medulla pin (>= {MIN_PIN} medulla sites) of {len(G)}")
    big = [g for g, n in pins.group.value_counts().items() if n >= 60]
    T = []
    for g in sorted(big):
        m = (pins.group == g).to_numpy()
        med, reg = tiling(P[m])
        T.append(dict(group=g, cells=int(m.sum()), nn_um=med, regularity=reg))
    T = pd.DataFrame(T).set_index("group")
    ref = T[T.cells >= 150].regularity.idxmax()
    spacing = float(T.nn_um[ref])
    print(f"column spacing taken from the most regular group ({ref}): {spacing:.2f} um at depth 0.5 "
          f"(lamina-axon bundles at the distal face: 6.1-6.2 um)")
    Rm, O = close_ratio(P, pins.group.to_numpy(), spacing)
    for g in T.index:
        m = (pins.group == g).to_numpy()
        pc = per_column(P[m], spacing)
        T.loc[g, "nn_spacings"] = T.nn_um[g] / spacing
        T.loc[g, "per_column_median"] = np.median(pc)
        T.loc[g, "per_column_q75"] = np.percentile(pc, 75)
        T.loc[g, "per_column_q95"] = np.percentile(pc, 95)
        T.loc[g, "close_within"] = Rm.loc[g, g]
        T.loc[g, "close_pairs"] = O.loc[g, g]
    print("(1) every group alone:")
    print(T.round(2).to_string())
    print("    between groups, observed / expected close pairs:")
    print(Rm.loc[T.index, T.index].round(2).to_string())
    # the same with a second close limit, to see that the result does not hang on 0.45
    for cl in (0.3, 0.6):
        R2, _ = close_ratio(P, pins.group.to_numpy(), spacing, close=cl)
        print(f"    close limit {cl}: within-group ratios", {g: round(float(R2.loc[g, g]), 2) for g in T.index})
    print("(2) inside each group: what separates the two cells of one column?")
    out = {}
    cols = ["n_sites", "r_io", "f_LA", "f_ME", "f_LO", "f_LOP", "d05", "d50", "d95", "mo", "mi", "lat_ME", "lat90_ME",
            "lat_LO", "lo_med", "out_T4_ME", "out_T5_LO", "in_T45", "t4_share"]
    for g in T.index:
        if T.close_pairs[g] < 30:
            print(f"  {g}: {int(T.close_pairs[g])} close pairs: too few")
            continue
        m = (pins.group == g).to_numpy()
        cells = pins.cell[m].to_numpy()
        Rg = R.loc[cells]
        B = IT.blocks(Rg)
        for use, nm in ((["shape", "depth"], "morphology"), (["shape", "depth", "contacts"], "morphology + wiring")):
            Z = IT.embed(B, use)
            r = pair_split(P[m], Z, spacing, raw=Rg[[c for c in cols if c in Rg]], tag=f"{g} {nm}")
            if "lab" in r:
                out[(g, nm)] = pd.DataFrame({"cell": cells, "group": g, "features": nm, "half": r["lab"], "x": r["x"]})
                for h in (0, 1):
                    mh = r["lab"] == h
                    wr, nobs = within_ratio(P[m][mh], spacing, P)
                    pc = per_column(P[m][mh], spacing)
                    print(f"      half {h}: {int(mh.sum())} cells, close pairs inside {nobs} ({wr:.2f} of a random draw), "
                          f"cells per column upper quartile {np.percentile(pc, 75):.2f}")
    if out:
        pd.concat(out.values()).to_csv(os.path.join(d, "input_column_split.tsv"), sep="\t", index=False)
    pins.to_csv(os.path.join(d, "input_column_pins.tsv"), sep="\t", index=False)
    T.to_csv(os.path.join(d, "input_column_groups.tsv"), sep="\t")
    print("written input_column_pins.tsv, input_column_groups.tsv, input_column_split.tsv in", d)


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 60)
    fly()
    aedes(sys.argv[1])
