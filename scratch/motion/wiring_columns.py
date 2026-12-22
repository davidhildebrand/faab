"""Column assignment by WIRING (David 2026-12-22: "Let's work on column assignment by wiring bundle, then.").
A medulla cell's column = the column (lamina bundle) whose L1-L5 axons give it the most synapses. Checked first on the
fly, where every cell has a published column (neuPrint optic-lobe:v1.1, assignedOlHex1/2), then applied to Aedes.

fly      Gather (once, cached): every L1-L5 -> target connection for the medulla types in TARGETS, with both cells'
         published columns (one neuPrint query per target type, PAUSE apart; neuPrint, not CAVE).
         -> figures/motion/fly/wiring_lamina.parquet
         Test: per target cell the wiring column (most L1-L5 synapses) against its own published column; exact, or a
         neighbour; the share of its lamina input from the top column. Then the same after degrading the fly to what
         Aedes has: lamina synapses thinned to N_AEDES per cell (binomial), and only a fraction of the lamina axons
         labeled (random per axon). Writes figures/motion/fly/wiring_columns_fly.tsv (per type x condition) and
         wiring_columns_fly_calib.tsv (exact rate by top share and synapse count, for confidence tiers).
divergence / reach   Aedes vs fly: one Aedes L1 / L5 axon spreads its Mi1-like output over its top target and the
         ring of neighbours (~40% / ~40% / ~12% at two columns; fly 95% home).
centroid THE POSITION RULE (David 2026-12-22: "Start with the position rule"): a cell's position = the synapse-
         weighted centre of ALL its labeled input axons, not its top axon. Fly test with the Aedes spread put in
         (each fly L1 / L5 -> Mi1 connection kept 42% at home, 41% shared over the 6 neighbouring Mi1, 12% over the 12
         at ~2 columns), thinned to N_AEDES synapses, axons labeled at random: argmax vs centroid, exact / within one.
         Aedes: per cell with labeled lamina input, the input centre and the top axon against the cell's own home
         position on the flat chart (columns of 5.9 um), raw and with each group's mean offset removed (leave-one-
         out), against the same cells paired at random (chance).
Usage: wiring_columns.py fly | divergence | reach | centroid"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402

LAMINA = ["L1", "L2", "L3", "L4", "L5"]
TARGETS = ["Mi1", "Mi4", "Mi9", "Tm1", "Tm2", "Tm9", "Tm20", "Tm3", "C3", "T1", "Mi15", "Tm4", "Tm21"]
PAUSE = 2.0
N_AEDES = 32          # median labeled-lamina synapses of an Aedes Mi1-like cell (trunks_stack_wiring_groups.tsv)
LABELED = (1.0, 0.6, 0.4, 0.15)
REPS = 20


def gather_fly():
    out = os.path.join(run_dir("fly"), "wiring_lamina.parquet")
    if os.path.exists(out):
        return pd.read_parquet(out)
    from faab.clients.neuprint import OPTIC_LOBE, client
    c = client(OPTIC_LOBE)
    parts = []
    for t in TARGETS:
        time.sleep(PAUSE)
        cy = (f"MATCH (l:Neuron)-[w:ConnectsTo]->(n:Neuron) WHERE l.type IN {LAMINA} AND n.type = '{t}' "
              "RETURN l.bodyId AS pre, l.type AS pre_type, l.assignedOlHex1 AS ph1, l.assignedOlHex2 AS ph2, "
              "n.bodyId AS post, n.type AS post_type, n.assignedOlHex1 AS h1, n.assignedOlHex2 AS h2, w.weight AS w")
        d = c.fetch_custom(cy)
        print(f"  {t}: {len(d)} connections onto {d.post.nunique()} cells", flush=True)
        parts.append(d)
    D = pd.concat([p for p in parts if len(p)], ignore_index=True)
    D.to_parquet(out, index=False)
    return D


def hex_neighbours(D):
    """the six neighbour steps of the published hex convention, read from the data: the commonest (dh1, dh2) between a
    cell's column and the columns of the lamina axons that feed it (the home column excluded)"""
    d = D.dropna(subset=["ph1", "ph2", "h1", "h2"])
    dd = pd.DataFrame({"a": (d.ph1 - d.h1).astype(int), "b": (d.ph2 - d.h2).astype(int), "w": d.w})
    dd = dd[(dd.a != 0) | (dd.b != 0)]
    top = dd.groupby(["a", "b"]).w.sum().sort_values(ascending=False)
    steps = [tuple(map(int, s)) for s in top.index[:6]]
    return steps, top.head(10)


def score(D, steps, rng=None, n_keep=None, labeled=1.0):
    """per target cell: wiring column (most synapses), exact match, neighbour, top share, synapses used"""
    d = D.dropna(subset=["ph1", "ph2", "h1", "h2"])
    if labeled < 1.0:
        pres = d.pre.unique()
        keep = set(pres[rng.random(len(pres)) < labeled])
        d = d[d.pre.isin(keep)]
    if n_keep is not None:
        tot = d.groupby("post").w.transform("sum").to_numpy(float)
        p = np.clip(n_keep / tot, 0, 1)
        d = d.assign(w=rng.binomial(d.w.to_numpy(np.int64), p))
        d = d[d.w > 0]
    col = d.assign(col=list(zip(d.ph1.astype(int), d.ph2.astype(int))))
    W = col.groupby(["post", "col"]).w.sum().reset_index()
    tot = W.groupby("post").w.sum()
    W = W.sort_values(["post", "w"], ascending=[True, False])
    first = W.drop_duplicates("post").set_index("post")
    second = W.groupby("post").w.apply(lambda s: s.iloc[1] if len(s) > 1 else 0)
    own = d.drop_duplicates("post").set_index("post")[["post_type", "h1", "h2"]]
    R = own.join(first.rename(columns={"w": "w_top"})).join(tot.rename("syn")).join(second.rename("w_2nd"))
    R = R.dropna(subset=["col"])
    oh = list(zip(R.h1.astype(int), R.h2.astype(int)))
    R["exact"] = [c == o for c, o in zip(R.col, oh)]
    R["nbr"] = [(c[0] - o[0], c[1] - o[1]) in steps for c, o in zip(R.col, oh)]
    R["share"] = R.w_top / R.syn
    R["margin"] = (R.w_top - R.w_2nd) / R.syn
    return R


def fly():
    D = gather_fly()
    steps, top = hex_neighbours(D)
    print(f"fly: {len(D)} L1-L5 -> target connections, {D.post.nunique()} target cells; neighbour steps of the hex "
          f"convention (from the lamina input off the home column): {steps}")
    rng = np.random.default_rng(0)
    rows, calib = [], []
    conds = [("all synapses, all axons", None, 1.0)] + [
        (f"{N_AEDES} synapses, {int(f * 100)}% of axons labeled", N_AEDES, f) for f in LABELED]
    for name, nk, f in conds:
        reps = 1 if (nk is None and f == 1.0) else REPS
        Rs = [score(D, steps, rng, nk, f) for _ in range(reps)]
        R = pd.concat(Rs)
        for t, s in list(R.groupby("post_type")) + [("all", R)]:
            rows.append(dict(condition=name, type=t, cells=int(len(s) / reps), syn=float(s.syn.median()),
                             share_top=float(s.share.median()), exact=float(s.exact.mean()),
                             exact_or_nbr=float((s.exact | s.nbr).mean())))
        if nk is not None:
            R = R.assign(condition=name)
            calib.append(R)
    O = pd.DataFrame(rows)
    d = run_dir("fly")
    O.to_csv(os.path.join(d, "wiring_columns_fly.tsv"), sep="\t", index=False)
    piv = O.pivot_table(index="type", columns="condition", values="exact").round(2)
    print("\nEXACT: wiring column = published column (share of cells), by type and condition:")
    print(piv.to_string())
    print("\nEXACT OR A NEIGHBOUR:")
    print(O.pivot_table(index="type", columns="condition", values="exact_or_nbr").round(2).to_string())
    print("\nfull data: lamina synapses per cell (median) and share from the top column:")
    print(O[O.condition == conds[0][0]][["type", "cells", "syn", "share_top"]].round(2).to_string(index=False))
    C = pd.concat(calib)
    C["share_bin"] = pd.cut(C.share, [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01])
    C["margin_bin"] = pd.cut(C.margin, [-0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01])
    cal = C.groupby(["condition", "margin_bin"], observed=True).agg(cells=("exact", "size"), exact=("exact", "mean"),
                                                                    exact_or_nbr=("nbr", "mean")).reset_index()
    cal["exact_or_nbr"] = C.groupby(["condition", "margin_bin"], observed=True).apply(
        lambda s: (s.exact | s.nbr).mean()).to_numpy()
    cal.to_csv(os.path.join(d, "wiring_columns_fly_calib.tsv"), sep="\t", index=False)
    print("\nCALIBRATION (degraded fly): exact rate by MARGIN = (top column - second column) / lamina synapses:")
    print(cal.round(2).to_string(index=False))


def _spread(P, n_target=None, rng=None):
    """P: pre, pre_type, post, w (one row per connected pair). Per TARGET cell: share of its lamina synapses from its
    single top lamina axon, axons giving any. Per LAMINA AXON: share of its synapses onto these targets that go to its
    top target, targets reached. With n_target, each target's lamina input is thinned to about n_target synapses."""
    P = P[P.w > 0]
    if n_target is not None:
        tot = P.groupby("post").w.transform("sum").to_numpy(float)
        P = P.assign(w=rng.binomial(P.w.to_numpy(np.int64), np.clip(n_target / tot, 0, 1)))
        P = P[P.w > 0]
    g = P.groupby("post").w
    tgt = pd.DataFrame({"syn": g.sum(), "top_axon_share": g.max() / g.sum(), "axons": g.size()})
    h = P.groupby(["pre", "pre_type"]).w
    ax = pd.DataFrame({"syn": h.sum(), "top_target_share": h.max() / h.sum(), "targets": h.size()}).reset_index()
    return tgt, ax


def divergence(run="20261206"):
    """Is the lamina -> medulla wiring one-to-one in Aedes as in the fly? No columns needed: per target cell, how much
    of its labeled lamina input comes from ONE axon; per lamina axon, how much of its output onto the group goes to ONE
    target. Aedes: labeled L1-L5 (cells.tsv) onto the shape groups (clusters.tsv; Mi1-like = c01 + c09) from the run's
    synapse table; fly: the same types from wiring_lamina.parquet, thinned to the Aedes synapse count per target."""
    d = run_dir(run)
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    S = S.assign(pre=S.pre.astype(str), post=S.post.astype(str))
    lam = C[C.label.isin(LAMINA)].set_index("id").label
    grp = K.set_index("cell").cluster.replace({"c01": "Mi1-like", "c09": "Mi1-like"})
    A = S[S.pre.isin(lam.index) & S.post.isin(grp.index)]
    A = A.groupby(["pre", "post"]).size().rename("w").reset_index()
    A = A.assign(pre_type=A.pre.map(lam), group=A.post.map(grp))
    F = gather_fly()
    rng = np.random.default_rng(0)
    # the Aedes shape groups lump fly types (clusters.tsv nearest_fly), so the fly side is also run on the pooled types
    pairs = [("Mi1-like", ["L1", "L5"], ["Mi1"]), ("Mi1-like", ["L1", "L5"], ["Mi1", "Mi9", "Mi4"]),
             ("c02", ["L2", "L3"], ["Tm1"]), ("c02", ["L2", "L3"], ["Tm1", "Tm2", "Tm4"]),
             ("c04", ["L2", "L3"], ["Tm9"]), ("c04", ["L2", "L3"], ["Tm1", "Tm4", "Tm9"])]
    rows = []
    for wmin in (1, 3):
      for ag, ltypes, ft in pairs:
        a = A[(A.group == ag) & A.pre_type.isin(ltypes) & (A.w >= wmin)]
        ta, xa = _spread(a)
        ta = ta[ta.syn >= 5]
        n_med = float(ta.syn.median())
        f = F[F.post_type.isin(ft) & F.pre_type.isin(ltypes)][["pre", "pre_type", "post", "w"]]
        f = f.assign(w=rng.binomial(f.w.to_numpy(np.int64), np.clip(
            n_med / f.groupby("post").w.transform("sum").to_numpy(float), 0, 1)))
        tf, xf = _spread(f[f.w >= wmin])
        tf = tf[tf.syn >= 5]
        # per lamina axon, only axons with enough output onto the group to tell (>= 10 synapses)
        xa, xf = xa[xa.syn >= 10], xf[xf.syn >= 10]
        rows.append(dict(min_pair=wmin, aedes=ag, fly="+".join(ft), lamina=" + ".join(ltypes), aedes_targets=len(ta),
                         syn_per_target=n_med,
                         aedes_top_axon=float(ta.top_axon_share.median()), fly_top_axon=float(tf.top_axon_share.median()),
                         aedes_axons_per_target=float(ta.axons.median()), fly_axons_per_target=float(tf.axons.median()),
                         aedes_lamina_axons=len(xa), aedes_top_target=float(xa.top_target_share.median()),
                         fly_top_target=float(xf.top_target_share.median()),
                         aedes_targets_per_axon=float(xa.targets.median()), fly_targets_per_axon=float(xf.targets.median())))
    O = pd.DataFrame(rows)
    O.to_csv(os.path.join(d, "wiring_divergence.tsv"), sep="\t", index=False)
    print("Lamina -> medulla wiring, Aedes vs fly (fly thinned to the Aedes synapses per target). Per TARGET: share of its "
          "lamina input from its top axon, axons giving any. Per LAMINA AXON (>= 10 synapses onto the group): share "
          "going to its top target, targets reached:")
    print(O.round(2).to_string(index=False))


def reach(run="20261206", spacing=5.9):
    """Where are the several Mi1-like targets of ONE Aedes L1 / L5 axon? Positions = the cells' home positions on the
    flat chart (home_positions.tsv, u v um); distances in columns of `spacing` um (the true spacing after the missing-
    cell correction, mi1_missing_sim.py). Per axon with >= 2 targets (pairs of >= 3 synapses): each target's distance
    from the axon's TOP target, and the share of the axon's synapses at 0, ~1, ~2 columns from it. Control: the same
    for the fly (columns known: hex distance of Mi1 targets of L1 / L5, from wiring_lamina.parquet)."""
    d = run_dir(run)
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    H = pd.read_csv(os.path.join(d, "home_positions.tsv"), sep="\t", dtype={"cell": str}).set_index("cell")
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    S = S.assign(pre=S.pre.astype(str), post=S.post.astype(str))
    lam = C[C.label.isin(["L1", "L5"])].set_index("id").label
    mi1 = set(K[K.cluster.isin(["c01", "c09"])].cell)
    A = S[S.pre.isin(lam.index) & S.post.isin(mi1)].groupby(["pre", "post"]).size().rename("w").reset_index()
    A = A[(A.w >= 3) & A.post.isin(H.index)]
    A[["u", "v"]] = H.loc[A.post, ["u", "v"]].to_numpy(float)
    rows = []
    for pre, g in A.groupby("pre"):
        if len(g) < 2:
            continue
        g = g.sort_values("w", ascending=False)
        dist = np.linalg.norm(g[["u", "v"]].to_numpy() - g[["u", "v"]].to_numpy()[0], axis=1) / spacing
        for dd, w in zip(dist[1:], g.w.to_numpy()[1:]):
            rows.append(dict(pre=pre, type=lam[pre], dist=dd, w=w, w_top=g.w.iloc[0], total=g.w.sum()))
    R = pd.DataFrame(rows)
    bins = [0, 0.5, 1.5, 2.5, 99]
    R["ring"] = pd.cut(R.dist, bins, labels=["same place (< 0.5)", "~1 column", "~2 columns", "farther"])
    tot = A.groupby("pre").w.sum()
    top = A.groupby("pre").w.max()
    multi = R.pre.unique()
    share = R.groupby(["pre", "ring"], observed=False).w.sum().unstack(fill_value=0)
    share = share.div(tot[share.index], axis=0)
    share.insert(0, "top target", (top[share.index] / tot[share.index]).to_numpy())
    print(f"Aedes: {A.pre.nunique()} labeled L1 / L5 axons with Mi1-like targets (pairs >= 3 synapses), {len(multi)} with "
          f">= 2 targets. Share of an axon's Mi1-like synapses by distance from its TOP target ({spacing} um columns), "
          "median over axons [mean]:")
    print(pd.DataFrame({"median": share.median(), "mean": share.mean()}).round(2).to_string())
    st = C.set_index("id").status.fillna("")
    done = np.array([any(k in str(st.get(r, "")) for k in ("adequate", "proofread", "checked")) for r in share.index])
    for name, m in (("axons adequate / proofread", done), ("other axons", ~done)):
        print(f"   {name} ({int(m.sum())}): top target {share[m]['top target'].mean():.2f}, ~1 column "
              f"{share[m]['~1 column'].mean():.2f}, ~2 columns {share[m]['~2 columns'].mean():.2f} (means)")
    print("   second targets by distance (count, median synapses):")
    print(R.groupby("ring", observed=False).agg(n=("w", "size"), w=("w", "median")).to_string())
    # fly: Mi1 targets of L1 / L5 in hex steps from the top target
    F = gather_fly()
    F = F[(F.post_type == "Mi1") & F.pre_type.isin(["L1", "L5"]) & (F.w >= 3)].dropna(subset=["h1", "h2"])
    fr = []
    for pre, g in F.groupby("pre"):
        g = g.sort_values("w", ascending=False)
        a, b = (g.h1 - g.h1.iloc[0]).to_numpy(int), (g.h2 - g.h2.iloc[0]).to_numpy(int)
        hd = np.where(a * b > 0, np.maximum(np.abs(a), np.abs(b)), np.abs(a) + np.abs(b))   # steps (1,1),(1,0),(0,1)
        fr.append(dict(top=g.w.iloc[0] / g.w.sum(), ring1=g.w.to_numpy()[hd == 1].sum() / g.w.sum(),
                       ring2plus=g.w.to_numpy()[hd >= 2].sum() / g.w.sum(), targets=len(g)))
    Fr = pd.DataFrame(fr)
    print(f"fly: {len(Fr)} L1 / L5 axons onto Mi1 (pairs >= 3 synapses): top target {Fr.top.median():.2f} "
          f"[{Fr.top.mean():.2f}], one column away {Fr.ring1.mean():.2f}, farther {Fr.ring2plus.mean():.2f} (means); "
          f"targets per axon median {Fr.targets.median():.0f}")
    R.to_csv(os.path.join(d, "wiring_reach.tsv"), sep="\t", index=False)


def hex_xy(h1, h2):
    """published fly hex (neighbour steps (+-1, 0), (0, +-1), +-(1, 1)) -> planar, unit spacing"""
    h1, h2 = np.asarray(h1, float), np.asarray(h2, float)
    return np.c_[h1 - 0.5 * h2, (np.sqrt(3) / 2) * h2]


def _fly_spread(F, home=0.42, ring1=0.41, ring2=0.12):
    """the fly L1 / L5 -> Mi1 connections with the Aedes spread put in: expected (float) weights"""
    from scipy.spatial import cKDTree
    F = F[(F.post_type == "Mi1") & F.pre_type.isin(["L1", "L5"])].dropna(subset=["ph1", "ph2", "h1", "h2"])
    mi = F.drop_duplicates("post")[["post", "h1", "h2"]]
    mi = mi.drop_duplicates(["h1", "h2"])
    xy = hex_xy(mi.h1, mi.h2)
    tree = cKDTree(xy)
    posts = mi.post.to_numpy()
    rows = []
    for (pre, ptype, ph1, ph2), g in F.groupby(["pre", "pre_type", "ph1", "ph2"]):
        for h1, h2, w in zip(g.h1, g.h2, g.w):
            c = hex_xy([h1], [h2])[0]
            near = tree.query_ball_point(c, 2.1)
            d = np.linalg.norm(xy[near] - c, axis=1)
            r1 = [n for n, dd in zip(near, d) if 0.5 < dd < 1.5]
            r2 = [n for n, dd in zip(near, d) if 1.5 <= dd < 2.1]
            j0 = [n for n, dd in zip(near, d) if dd <= 0.5]
            for js, share in ((j0, home), (r1, ring1), (r2, ring2)):
                for j in js:
                    rows.append((pre, ptype, ph1, ph2, posts[j], w * share / max(len(js), 1)))
    S = pd.DataFrame(rows, columns=["pre", "pre_type", "ph1", "ph2", "post", "w"])
    S = S.groupby(["pre", "pre_type", "ph1", "ph2", "post"]).w.sum().reset_index()
    own = mi.set_index("post")
    return S.join(own, on="post"), xy, mi


def _assign(S, xy_cols, tree):
    """per target: argmax column and centroid column (the nearest column to the weighted centre of the input axons)"""
    S = S.assign(px=hex_xy(S.ph1, S.ph2)[:, 0], py=hex_xy(S.ph1, S.ph2)[:, 1])
    out = []
    for post, g in S.groupby("post"):
        w = g.w.to_numpy(float)
        col = g.groupby(["ph1", "ph2"]).w.sum().idxmax()
        top = hex_xy([col[0]], [col[1]])[0]
        cen = (g[["px", "py"]].to_numpy() * w[:, None]).sum(0) / w.sum()
        own = hex_xy([g.h1.iloc[0]], [g.h2.iloc[0]])[0]
        jc = tree.query(cen)[1]
        out.append(dict(post=post, syn=w.sum(), top_err=np.linalg.norm(top - own),
                        cen_err=np.linalg.norm(xy_cols[jc] - own), cen_dist=np.linalg.norm(cen - own)))
    return pd.DataFrame(out)


def centroid(run="20261206", spacing=5.9):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    F = gather_fly()
    Sd, xy, mi = _fly_spread(F)
    S1 = F[(F.post_type == "Mi1") & F.pre_type.isin(["L1", "L5"])].dropna(subset=["ph1", "ph2", "h1", "h2"])
    S1 = S1[["pre", "pre_type", "ph1", "ph2", "post", "w"]].join(mi.set_index("post"), on="post").dropna(subset=["h1"])
    tree = cKDTree(xy)
    rows = []
    for wiring, S in (("fly wiring (one to one)", S1), ("Aedes-like spread", Sd)):
        for f in (1.0, 0.4, 0.15):
            res = []
            for _ in range(5 if f < 1 else 1):
                s = S
                if f < 1:
                    pres = s.pre.unique()
                    s = s[s.pre.isin(set(pres[rng.random(len(pres)) < f]))]
                tot = s.groupby("post").w.transform("sum").to_numpy(float)
                s = s.assign(w=rng.poisson(s.w.to_numpy(float) * N_AEDES / tot))
                s = s[s.w > 0]
                r = _assign(s, xy, tree)
                res.append(r[r.syn >= 5])
            r = pd.concat(res)
            rows.append(dict(wiring=wiring, labeled=f, cells=int(len(r) / len(res)),
                             argmax_exact=float((r.top_err < 0.5).mean()), centroid_exact=float((r.cen_err < 0.5).mean()),
                             argmax_within1=float((r.top_err < 1.5).mean()), centroid_within1=float((r.cen_err < 1.5).mean()),
                             centre_off_columns=float(r.cen_dist.median())))
    O = pd.DataFrame(rows)
    O.to_csv(os.path.join(run_dir("fly"), "wiring_centroid_fly.tsv"), sep="\t", index=False)
    print(f"FLY Mi1 (L1 + L5 input, {N_AEDES} synapses per cell, cells with >= 5 labeled synapses): TOP-COLUMN rule vs "
          "INPUT-CENTRE rule, share exactly right / within one column; median distance of the input centre from the "
          "true column:")
    print(O.round(2).to_string(index=False))

    # ---- Aedes: input centre vs top axon vs the cell's own home position
    d = run_dir(run)
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    H = pd.read_csv(os.path.join(d, "home_positions.tsv"), sep="\t", dtype={"cell": str}).set_index("cell")
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    S = S.assign(pre=S.pre.astype(str), post=S.post.astype(str))
    lam = C[C.label.isin(LAMINA)].set_index("id").label
    grp = K.set_index("cell").cluster.replace({"c01": "Mi1-like", "c09": "Mi1-like"})
    A = S[S.pre.isin(lam.index) & S.post.isin(grp.index)].groupby(["pre", "post"]).size().rename("w").reset_index()
    A = A[A.pre.isin(H.index) & A.post.isin(H.index)]
    A[["au", "av"]] = H.loc[A.pre, ["u", "v"]].to_numpy(float)
    out = []
    for post, g in A.groupby("post"):
        w = g.w.to_numpy(float)
        if w.sum() < 5:
            continue
        cen = (g[["au", "av"]].to_numpy() * w[:, None]).sum(0) / w.sum()
        top = g[["au", "av"]].to_numpy()[np.argmax(w)]
        out.append(dict(cell=post, group=grp[post], syn=w.sum(), axons=len(g), top_share=w.max() / w.sum(),
                        cu=cen[0], cv=cen[1], tu=top[0], tv=top[1], hu=H.u[post], hv=H.v[post]))
    R = pd.DataFrame(out)
    rows = []
    for gname, s in list(R.groupby("group")) + [("all", R)]:
        if len(s) < 15:
            continue
        own = s[["hu", "hv"]].to_numpy()
        res = dict(group=gname, cells=len(s), syn=float(s.syn.median()), axons=float(s.axons.median()))
        for rule, cols in (("centre", ["cu", "cv"]), ("top_axon", ["tu", "tv"])):
            P = s[cols].to_numpy()
            off = P - own
            loo = (off.sum(0)[None] - off) / max(len(off) - 1, 1)          # the group's mean offset without the cell
            raw = np.linalg.norm(off, axis=1) / spacing
            cor = np.linalg.norm(off - loo, axis=1) / spacing
            nul = np.median([np.median(np.linalg.norm(P[rng.permutation(len(P))] - own, axis=1)) / spacing
                             for _ in range(200)])
            res.update({f"{rule}_raw": float(np.median(raw)), f"{rule}_corrected": float(np.median(cor)),
                        f"{rule}_within_half": float((cor < 0.5).mean()), f"{rule}_chance": float(nul)})
        rows.append(res)
    O2 = pd.DataFrame(rows)
    O2.to_csv(os.path.join(d, "wiring_centroid_aedes.tsv"), sep="\t", index=False)
    R.to_csv(os.path.join(d, "wiring_centroid_cells.tsv"), sep="\t", index=False)
    print(f"\nAEDES (labeled L1-L5 input >= 5 synapses): distance from the cell's own home position, in columns of "
          f"{spacing} um, median; raw, after the group's mean offset (leave-one-out), share within half a column, and "
          "chance (same cells paired at random):")
    print(O2.round(2).to_string(index=False))


if __name__ == "__main__":
    {"fly": fly, "divergence": divergence, "reach": reach, "centroid": centroid}[sys.argv[1]](*sys.argv[2:])
