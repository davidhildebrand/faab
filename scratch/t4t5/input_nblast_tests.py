"""Skeleton shape (NBLAST) of the T4 / T5 input cells: does it split the big groups into types?

usage:  input_nblast_tests.py RUN        (after input_skeletons.py RUN and input_column_tests.py RUN)

Every cell is moved into its own column frame before any comparison: origin = its pin (medulla arbor line at depth
0.5), third axis = the local column axis, first axis = one fixed direction of the medulla sheet projected into the
plane across the column, depth rescaled to the median medulla thickness. So cells from anywhere in the eye lie on top
of each other and only shape is left. Points = the skeleton resampled every STEP um, kept from just outside the distal
face to just past the proximal face (the medulla part; the path to the lobula differs by region and is left out).
NBLAST all-by-all inside a group -> (a) clusters (Ward on the scores), with stability, the regional check, and the
column check (the two cells of one column must fall in different clusters if the clusters are columnar types),
(b) the column-pair direction of input_column_tests.pair_split on the NBLAST coordinates and on plain skeleton
measures (cable, branch points, widths, tilt, cell body position).
Fly control first: 57 cells of each of 10 types in one patch (figures/motion/fly/trunk_skels.pkl), single types and
merged pairs, with the same code.
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "motion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
import input_column_tests as CT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402

warnings.filterwarnings("ignore")
STEP = 1.0                 # um between resampled skeleton points
DEPTH_KEEP = (-0.05, 1.05)  # medulla depth range of the points that go into NBLAST
MIN_PTS = 30


# ------------------------------------------------------------------ skeleton -> points in the cell's column frame
def edges_um(nodes, scale):
    """(child xyz, parent xyz, child radius) in um of a node table with node / parent columns"""
    idc = "node_id" if "node_id" in nodes else "node"
    pc = "parent_id" if "parent_id" in nodes else "parent"
    xyz = nodes.set_index(idc)[["x", "y", "z"]].astype(float) * scale
    has = nodes[pc].isin(xyz.index).to_numpy()
    A = xyz.loc[nodes[idc][has]].to_numpy()
    B = xyz.loc[nodes[pc][has]].to_numpy()
    return A, B


def resample(A, B, step=STEP):
    """points every `step` um along every edge (edge midpoints for short edges)"""
    L = np.linalg.norm(A - B, axis=1)
    n = np.maximum(1, np.round(L / step).astype(int))
    out = []
    for k in np.unique(n):
        m = n == k
        t = (np.arange(k) + 0.5) / k
        out.append((A[m][:, None, :] + (B[m] - A[m])[:, None, :] * t[None, :, None]).reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3)), float(L.sum())


def frame_of(pin, F, g0, axis=None):
    """axes of a cell's frame. Third axis = the cell's OWN arbor line (2026-12-30: with the sheet normal instead, a
    single fly type split 'stably' in two by region, because columns are tilted against the sheet by a few degrees
    that change over the eye), turned toward the inner face."""
    e3 = F.normal(pin[None])[0] if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
    if F.depth((pin + 4.0 * e3)[None])[0][0] < F.depth((pin - 4.0 * e3)[None])[0][0]:
        e3 = -e3
    e1 = g0 - (g0 @ e3) * e3
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(e3, e1), e3


def local(P, pin, F, g0, thick, axis=None):
    """points P in the cell's column frame: (u, v lateral um, w = (depth - 0.5) x median thickness), and depth"""
    e1, e2, e3 = frame_of(pin, F, g0, axis)
    q = P - pin
    dep = F.depth(P)[0]
    return np.c_[q @ e1, q @ e2, (dep - 0.5) * thick], dep


def cell_table(skels, pins, F, scale, thick):
    """per cell: local points (for NBLAST) and plain skeleton measures"""
    g0 = np.linalg.svd(pins[["rx", "ry", "rz"]].to_numpy(float) - pins[["rx", "ry", "rz"]].to_numpy(float).mean(axis=0),
                       full_matrices=False)[2][0]
    pts, rows = {}, []
    for r in pins.itertuples():
        s = skels.get(r.cell)
        if s is None:
            continue
        nodes = s.nodes if hasattr(s, "nodes") else s
        A, B = edges_um(nodes, scale)
        if len(A) < 5:
            continue
        P, cable = resample(A, B)
        pin = np.array([r.rx, r.ry, r.rz], float)
        axis = np.array([r.ax, r.ay, r.az], float)
        Q, dep = local(P, pin, F, g0, thick, axis)
        ok = np.isfinite(dep)
        Q, dep = Q[ok], dep[ok]
        inme = (dep >= 0) & (dep <= 1)
        keep = (dep >= DEPTH_KEEP[0]) & (dep <= DEPTH_KEEP[1])
        if keep.sum() < MIN_PTS:
            continue
        pts[r.cell] = Q[keep]
        lat = np.linalg.norm(Q[:, :2], axis=1)
        row = dict(cell=r.cell, cable=cable, cab_me=float(inme.sum() * STEP), cab_distal=float((dep < -0.02).sum() * STEP),
                   cab_prox=float((dep > 1.02).sum() * STEP), top=float(np.percentile(dep[keep], 2)),
                   bottom=float(np.percentile(dep[keep], 98)))
        for nm, lo, hi in (("w_dist", 0.0, 0.33), ("w_mid", 0.33, 0.67), ("w_prox", 0.67, 1.0)):
            m = (dep >= lo) & (dep < hi)
            row[nm] = float(np.sqrt((lat[m] ** 2).mean())) if m.sum() >= 5 else np.nan
            row["c" + nm[1:]] = float(m.sum() * STEP)
        # tilt: lateral shift of the proximal third against the distal third (um, in the fixed sheet axes)
        md, mp = (dep >= 0) & (dep < 0.33), (dep >= 0.67) & (dep <= 1.0)
        if md.sum() >= 5 and mp.sum() >= 5:
            sh = Q[mp, :2].mean(axis=0) - Q[md, :2].mean(axis=0)
            row["tilt_u"], row["tilt_v"] = float(sh[0]), float(sh[1])
        # lateral elongation of the medulla arbor and its direction in the sheet axes (cos 2a, sin 2a)
        if inme.sum() >= 10:
            w, U = np.linalg.eigh(np.cov(Q[inme, :2].T))
            row["elong"] = float(np.sqrt(w[1] / (w[0] + 1e-9)))
            a = np.arctan2(U[1, 1], U[0, 1])
            row["dir_c"], row["dir_s"] = float(np.cos(2 * a)), float(np.sin(2 * a))
        # branching in the medulla: nodes with >= 2 children
        idc = "node_id" if "node_id" in nodes else "node"
        pc = "parent_id" if "parent_id" in nodes else "parent"
        nch = nodes[pc].value_counts()
        br = nodes[nodes[idc].isin(nch.index[nch >= 2])]
        if len(br):
            bd = F.depth(br[["x", "y", "z"]].to_numpy(float) * scale)[0]
            row["branch_me"] = int(((bd >= 0) & (bd <= 1)).sum())
            row["branch_depth"] = float(np.median(bd[(bd >= 0) & (bd <= 1)])) if ((bd >= 0) & (bd <= 1)).any() else np.nan
        # cell body = the thickest node, if it is thick: depth and lateral offset from the pin
        if "radius" in nodes:
            j = int(np.argmax(nodes.radius.to_numpy(float)))
            rad = float(nodes.radius.to_numpy(float)[j]) * scale
            pb = nodes[["x", "y", "z"]].to_numpy(float)[j] * scale
            qb, db = local(pb[None], pin, F, g0, thick, axis)
            row.update(body_radius=rad, body_depth=float(db[0]), body_lat=float(np.linalg.norm(qb[0, :2])),
                       body_u=float(qb[0, 0]), body_v=float(qb[0, 1]))
        rows.append(row)
    return pts, pd.DataFrame(rows).set_index("cell")


# ------------------------------------------------------------------ NBLAST and its coordinates
def nblast_matrix(pts, cells):
    import navis
    dps = []
    for c in cells:
        dp = navis.make_dotprops(pts[c], k=5)
        dp.units = "1 micrometer"
        dp.id = int(c)
        dps.append(dp)
    dps = navis.NeuronList(dps)
    S = navis.nblast_allbyall(dps, normalized=True, progress=False, n_cores=8)
    S = S.to_numpy(float)
    return (S + S.T) / 2


def mds(S, k=12):
    """classical scaling of the distance 1 - score: coordinates [n, k]"""
    D2 = (1 - S) ** 2
    n = len(D2)
    J = np.eye(n) - np.ones((n, n)) / n
    w, V = np.linalg.eigh(-0.5 * J @ D2 @ J)
    o = np.argsort(w)[::-1][:k]
    return V[:, o] * np.sqrt(np.maximum(w[o], 0))


def ward(Z, k):
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)


def stability(Z, lab, k, n=8):
    from sklearn.metrics import adjusted_rand_score
    out = []
    for s in range(n):
        idx = np.random.default_rng(s + 1).choice(len(Z), int(0.8 * len(Z)), replace=False)
        out.append(adjusted_rand_score(lab[idx], ward(Z[idx], k)))
    return float(np.median(out))


def regional(P, lab, k=6, n=200):
    """share of a cell's k nearest group members that carry its own label, against shuffled labels"""
    idx = cKDTree(P).query(P, k=k + 1)[1][:, 1:]
    obs = float((lab[idx] == lab[:, None]).mean())
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(n):
        s = rng.permutation(lab)
        sh.append((s[idx] == s[:, None]).mean())
    return obs, float(np.mean(sh)), float((np.array(sh) >= obs).mean())


def column_check(P, lab, spacing):
    """close pairs (one column) with both cells in the same cluster / the same with shuffled labels: 1 = the clusters
    ignore the columns, 0 = the two cells of a column are always in different clusters (columnar types)"""
    cp = cKDTree(P).query_pairs(CT.CLOSE * spacing, output_type="ndarray")
    if len(cp) < 15:
        return np.nan, len(cp), np.nan
    obs = (lab[cp[:, 0]] == lab[cp[:, 1]]).sum()
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(300):
        s = rng.permutation(lab)
        sh.append((s[cp[:, 0]] == s[cp[:, 1]]).sum())
    return float(obs / max(np.mean(sh), 1e-9)), len(cp), float((np.array(sh) <= obs).mean())


def pair_measures(P, X, S, spacing):
    """for groups with few close pairs: per measure, is the difference between the two cells of one column larger than
    between two neighbours (AUC, Mann-Whitney p)? Also the NBLAST score of close pairs against near pairs."""
    from scipy.stats import mannwhitneyu
    tr = cKDTree(P)
    cp = tr.query_pairs(CT.CLOSE * spacing, output_type="ndarray")
    far = tr.query_pairs(CT.NEAR[1] * spacing, output_type="ndarray")
    dfar = np.linalg.norm(P[far[:, 0]] - P[far[:, 1]], axis=1)
    npair = far[dfar >= CT.NEAR[0] * spacing]
    if len(cp) < 8 or len(npair) < 30:
        return ""
    sc, sn = S[cp[:, 0], cp[:, 1]], S[npair[:, 0], npair[:, 1]]
    u = mannwhitneyu(sc, sn)
    out = [f"{len(cp)} close pairs: NBLAST score {np.median(sc):.2f} vs neighbours {np.median(sn):.2f} (p {u.pvalue:.3f})"]
    rows = []
    Xs = (X - X.mean()) / (X.std() + 1e-9)
    for c in Xs:
        v = Xs[c].to_numpy(float)
        a, b = np.abs(v[cp[:, 0]] - v[cp[:, 1]]), np.abs(v[npair[:, 0]] - v[npair[:, 1]])
        u = mannwhitneyu(a, b)
        rows.append((c, u.statistic / (len(a) * len(b)), u.pvalue))
    rows.sort(key=lambda r: r[2])
    out.append("most different inside a column: " + ", ".join(f"{c} AUC {a:.2f} (p {p:.3f})" for c, a, p in rows[:4])
               + f" [{len(rows)} measures tested]")
    return "; ".join(out)


def effect(M, lab):
    """for a 2-way split: the measures with the largest standardized difference between the clusters"""
    a, b = M[lab == 0], M[lab == 1]
    d = (a.median() - b.median()) / (M.std() + 1e-9)
    o = d.abs().sort_values(ascending=False).head(5).index
    return ", ".join(f"{k} {a[k].median():.2f} vs {b[k].median():.2f}" for k in o)


MEAS = ["cable", "cab_me", "cab_distal", "cab_prox", "top", "bottom", "w_dist", "w_mid", "w_prox", "c_dist", "c_mid",
        "c_prox", "tilt_u", "tilt_v", "elong", "dir_c", "dir_s", "branch_me", "branch_depth", "body_radius", "body_depth",
        "body_lat"]


def measures_matrix(M):
    X = M[[c for c in MEAS if c in M]].copy()
    X = X.fillna(X.median())
    return X


def group_tests(tag, P, S, M, spacing, true=None):
    """the tests on one group: P pins, S NBLAST scores, M measures; `true` = known types (fly control)"""
    from sklearn.metrics import adjusted_rand_score
    Z = mds(S)
    X = measures_matrix(M)
    row = dict(group=tag, cells=len(P), nblast_median=float(np.median(S[np.triu_indices(len(S), 1)])))
    for k in (2, 3):
        lab = ward(Z, k)
        st = stability(Z, lab, k)
        reg = regional(P, lab)
        col = column_check(P, lab, spacing)
        sizes = np.sort(np.bincount(lab))[::-1]
        row.update({f"k{k}_sizes": "+".join(str(v) for v in sizes), f"k{k}_stability": st,
                    f"k{k}_same_nb": reg[0], f"k{k}_same_nb_shuf": reg[1], f"k{k}_col_ratio": col[0], f"k{k}_col_p": col[2]})
        if true is not None:
            row[f"k{k}_ari_types"] = float(adjusted_rand_score(true, lab))
        if k == 2:
            row["k2_diff"] = effect(X, lab)
            lab2 = lab
    r1 = CT.pair_split(P, Z, spacing, raw=X, verbose=False)
    r2 = CT.pair_split(P, X.to_numpy(float), spacing, raw=X, verbose=False)
    for nm, r in (("nb", r1), ("ms", r2)):
        row[f"pairs_{nm}_auc"] = r.get("auc_all", np.nan)
        row[f"pairs_{nm}_auc_dir"] = r.get("auc_dir_cv", np.nan)
        row[f"pairs_{nm}_inside"] = r.get("inside_ratio", np.nan)
        if true is not None and "lab" in r:
            row[f"pairs_{nm}_match"] = max((r["lab"] == true).mean(), (r["lab"] != true).mean())
        if "top" in r:
            row[f"pairs_{nm}_top"] = ", ".join(f"{k} {v:+.2f}" for k, v in r["top"].head(4).items())
    row["close_pairs"] = r1.get("close_pairs", 0)
    row["pair_measures"] = pair_measures(P, X, S, spacing)
    return row, lab2, Z


def show(rows):
    T = pd.DataFrame(rows)
    a = [c for c in T if not c.endswith("_top") and c not in ("k2_diff", "pair_measures")]
    print(T[a].round(2).to_string(index=False))
    for r in rows:
        print(f"  {r['group']}: 2 clusters differ in: {r.get('k2_diff', '')}")
        if r.get("pair_measures"):
            print(f"      {r['pair_measures']}")
        for nm in ("nb", "ms"):
            if f"pairs_{nm}_top" in r:
                print(f"      column pairs ({'NBLAST' if nm == 'nb' else 'measures'}) direction follows: {r[f'pairs_{nm}_top']}")


# ------------------------------------------------------------------ fly control
def fly():
    d = run_dir("fly")
    C = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    S = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    F = FT.fly_faces()["ME"]
    sk = pickle.load(open(os.path.join(d, "trunk_skels.pkl"), "rb"))["skel"]
    typ = dict(zip(C.id, C.type))
    pins, _ = CM.make_pins(S[S.cell.isin(set(sk))], F, min_sites=15)
    pins["type"] = pins.cell.map(typ)
    allp, _ = CM.make_pins(S[S.cell.map(typ) == "Mi1"], F, min_sites=15)
    spacing = CT.tiling(allp[["rx", "ry", "rz"]].to_numpy(float))[0]
    thick = 60.0
    line = pins[["rx", "ry", "rz"]].to_numpy(float)
    nrm = F.normal(line)
    t = np.arange(-80, 80.5, 0.5)
    th = []
    for c, a in zip(line[:60], nrm[:60]):
        dl = F.depth(c + np.outer(t, a))[0]
        m = (dl >= 0.02) & (dl <= 0.98)
        if m.sum() > 10:
            th.append((t[m].max() - t[m].min()) / 0.96)
    thick = float(np.median(th)) if th else thick
    pts, M = cell_table(sk, pins, F, 1.0, thick)
    pins = pins[pins.cell.isin(pts)].reset_index(drop=True)
    M = M.loc[pins.cell]
    print(f"\n==== FLY CONTROL: {len(pins)} skeletons of {pins.type.nunique()} types in one patch; column spacing "
          f"{spacing:.2f} um, medulla thickness {thick:.0f} um; points per cell {np.median([len(pts[c]) for c in pins.cell]):.0f}")
    cells = pins.cell.tolist()
    Sall = nblast_matrix(pts, cells)
    P = pins[["rx", "ry", "rz"]].to_numpy(float)
    ty = pins.type.to_numpy()
    from sklearn.metrics import adjusted_rand_score
    Z = mds(Sall)
    lab = ward(Z, pins.type.nunique())
    pur = pd.crosstab(lab, ty).max(axis=1).sum() / len(ty)
    print(f"all types together, Ward into {pins.type.nunique()} clusters on the NBLAST scores: purity {pur:.2f}, adjusted "
          f"Rand index {adjusted_rand_score(ty, lab):.2f}")
    rows = []
    print("cells per type:", pd.Series(ty).value_counts().to_dict())
    for a, b in (("Mi1", "Mi1"), ("Tm1", "Tm1"), ("Mi4", "Mi4"), ("Tm20", "Tm20"), ("Tm1", "Tm2"), ("Mi4", "Mi9"),
                 ("Tm2", "Tm20"), ("Mi1", "C3"), ("Mi1", "Mi4"), ("Tm1", "Tm20")):
        m = np.isin(ty, [a, b])
        r, _, _ = group_tests(a if a == b else f"{a}+{b}", P[m], Sall[np.ix_(m, m)], M[m], spacing,
                              true=None if a == b else (ty[m] == b).astype(int))
        rows.append(r)
    print("single types (a split here is a false one) and merged pairs (a split should find the types and pass the "
          "column check: col_ratio near 0):")
    show(rows)
    return spacing


# ------------------------------------------------------------------ Aedes
def aedes(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    F = fr["faces"]["ME"]
    pins = pd.read_csv(os.path.join(d, "input_column_pins.tsv"), sep="\t")
    sk = pickle.load(open(os.path.join(d, "input_skels.pkl"), "rb"))
    sk = {int(k): v for k, v in sk.items()}
    T = pd.read_csv(os.path.join(d, "input_column_groups.tsv"), sep="\t").set_index("group")
    spacing = float(T.nn_um[T[T.cells >= 150].regularity.idxmax()])
    thick = float(np.median(F.T1 - F.T0))
    pins = pins[pins.cell.isin(set(sk))].reset_index(drop=True)
    pts, M = cell_table(sk, pins, F, 0.001, thick)
    pins = pins[pins.cell.isin(pts)].reset_index(drop=True)
    M = M.loc[pins.cell]
    print(f"\n==== AEDES run {run}: {len(pins)} cells with a skeleton and a pin; column spacing {spacing:.2f} um, medulla "
          f"thickness {thick:.0f} um; points per cell {np.median([len(pts[c]) for c in pins.cell]):.0f}")
    print("skeleton measures by group (medians):")
    print(M.join(pins.set_index("cell").group).groupby("group")[[c for c in MEAS if c in M]].median().round(2).T.to_string())
    cells = pins.cell.tolist()
    Sall = nblast_matrix(pts, cells)
    np.save(os.path.join(d, "input_nblast_scores.npy"), Sall.astype(np.float32))
    P = pins[["rx", "ry", "rz"]].to_numpy(float)
    g = pins.group.to_numpy()
    from sklearn.metrics import adjusted_rand_score
    Z = mds(Sall)
    lab = ward(Z, len(set(g)))
    pur = pd.crosstab(lab, g).max(axis=1).sum() / len(g)
    print(f"all groups together, Ward into {len(set(g))} clusters on the NBLAST scores: purity against the wiring groups "
          f"{pur:.2f}, adjusted Rand index {adjusted_rand_score(g, lab):.2f}")
    print(pd.crosstab(pd.Series(lab, name="nblast cluster"), pd.Series(g, name="group")).to_string())
    rows, out = [], []
    for k in sorted(set(g)):
        m = g == k
        if m.sum() < 60:
            continue
        r, lab2, Zg = group_tests(k, P[m], Sall[np.ix_(m, m)], M[m], spacing)
        rows.append(r)
        out.append(pd.DataFrame({"cell": pins.cell[m].to_numpy(), "group": k, "nblast_half": lab2, "z1": Zg[:, 0], "z2": Zg[:, 1]}))
    print("inside each group:")
    show(rows)
    pd.concat(out).to_csv(os.path.join(d, "input_nblast_split.tsv"), sep="\t", index=False)
    M.join(pins.set_index("cell").group).to_csv(os.path.join(d, "input_nblast_measures.tsv"), sep="\t")
    pd.DataFrame(rows).to_csv(os.path.join(d, "input_nblast_groups.tsv"), sep="\t", index=False)
    print("written input_nblast_scores.npy, input_nblast_split.tsv, input_nblast_measures.tsv, input_nblast_groups.tsv in", d)


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 80)
    which = sys.argv[2] if len(sys.argv) > 2 else "both"
    if which in ("both", "fly"):
        fly()
    if which in ("both", "aedes"):
        aedes(sys.argv[1])
