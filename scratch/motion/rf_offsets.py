"""Receptive-field offsets of T4/T5 in column coordinates (#4 of the motion-literature plan, David 2026-12-06).
Network-free.

Method (Takemura 2013, 10.1038/nature12450: the offset between the Tm3 and Mi1 receptive-field components of a T4
predicts its preferred direction; Takemura 2017, 10.7554/eLife.24394 and Shinomiya 2019, 10.7554/eLife.40025: the
input types sit at different places along the dendrite, Mi9 / Tm9 on the tip side, Mi4 / C3 / CT1 at the base): every
input cell has a home column (where its medulla arbor is); a T4 / T5's receptive-field component for an input type =
its synapse-weighted mean home column over the cells of that type; the offset between the tip-side type and the
base-side / central types is the cell's direction axis in column (= eye) coordinates. It needs no skeleton, works
the same for T4 and T5 (the home column of a Tm cell is read in the medulla), and is measured in whole columns.

  fly           the test, with the published columns (assignedOlHex1/2) of the input cells of 480 T4/T5 of known
                subtype: offsets Mi9 - Mi4 and Mi9 - Mi1 (T4), Tm9 - (Tm1, Tm2, Tm4) (T5), by subtype: are there four
                directions, a opposite b, c opposite d, the two axes about 90 degrees apart? -> rf_fly.tsv
  fly           also the 'gradient' variant: per T4 / T5 the slope of its input cells' home columns against the
                position of their synapses along the dendrite (all synapses of the columnar inputs; no type names
                needed) - for species where the tip-side type is sparse or unnamed
  aedes RUN     on the flat medulla chart of aedes_map.py (home positions in columns; the Aedes anchors are too
                irregular for hexagonal addresses), with the clusters of aedes_cluster.py in the fly types' roles:
                T4 tip side = the L3-fed cluster (c06), middle = the Mi1-like anchors; T5 tip side = c03 + c04,
                middle = c02 + c12. Per T4 / T5: (a) offset tip - middle, (b) the gradient, (c) for T4 the dendrite's
                own branch direction (2026-11-24 table) carried onto the chart; then: do (a), (b), (c) agree, and
                do the directions go with the lobula-plate layer (the fly's four layers = four directions, Maisak
                2013, 10.1038/nature12320)? -> rf_aedes.tsv, rf_aedes.png
Angles: fly, in the planar column frame of faab.columns.hex_to_xy (b1 along 0 degrees, b2 at 60 degrees); Aedes, in the
flat chart (u, v) of aedes_map.py."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402

MIN_W = 3       # synapses a T4/T5 needs from a type for that component
PAIRS = {"T4": [("Mi9", ("Mi4",), "Mi9 - Mi4"), ("Mi9", ("Mi1",), "Mi9 - Mi1"), ("Mi1", ("Mi4",), "Mi1 - Mi4")],
         "T5": [("Tm9", ("Tm1", "Tm2", "Tm4"), "Tm9 - Tm1/2/4"), ("Tm9", ("Tm1",), "Tm9 - Tm1")]}


def components(E, xy):
    """E: edges (pre, post, w, pre_type); xy: {cell: (x, y)} home positions. -> DataFrame post, type, x, y, w"""
    E = E[E.pre.isin(xy)].copy()
    E["x"] = E.pre.map(lambda c: xy[c][0])
    E["y"] = E.pre.map(lambda c: xy[c][1])
    g = E.assign(wx=E.w * E.x, wy=E.w * E.y).groupby(["post", "pre_type"])[["w", "wx", "wy"]].sum().reset_index()
    g["x"], g["y"] = g.wx / g.w, g.wy / g.w
    return g.rename(columns={"pre_type": "type"})[["post", "type", "x", "y", "w"]]


def offsets(comp, kinds):
    """per T4/T5 cell and pair: the offset vector (dx, dy), its length (columns) and angle (degrees)"""
    rows = []
    for post, g in comp.groupby("post"):
        k = kinds.get(post, "")[:2]
        c = {r.type: r for r in g.itertuples()}
        for tip, base, name in PAIRS.get(k, []):
            bs = [c[b] for b in base if b in c and c[b].w >= MIN_W]
            if tip not in c or c[tip].w < MIN_W or not bs:
                continue
            wb = sum(b.w for b in bs)
            bx, by = sum(b.w * b.x for b in bs) / wb, sum(b.w * b.y for b in bs) / wb
            dx, dy = c[tip].x - bx, c[tip].y - by
            rows.append(dict(cell=post, kind=kinds.get(post, ""), pair=name, dx=dx, dy=dy, len=float(np.hypot(dx, dy)),
                             angle=float(np.degrees(np.arctan2(dy, dx))), w_tip=c[tip].w, w_base=wb))
    return pd.DataFrame(rows)


def gradient(syn, xy, min_syn=10, min_cells=2, min_sd=0.1):
    """syn: DataFrame post, pre, s (one row per synapse). xy: {cell: (x, y)} home positions. Per post cell: the
    slope of the input cells' home position against s (least squares over synapses, s clipped to -1 .. 2): a vector
    (columns per dendrite length) pointing from where the base-side inputs live to where the tip-side inputs live.
    -> DataFrame cell, gx, gy, len, angle, n_syn, n_cells"""
    syn = syn[syn.pre.isin(xy)].copy()
    syn["s"] = syn.s.clip(-1, 2)
    syn["x"] = syn.pre.map(lambda c: xy[c][0])
    syn["y"] = syn.pre.map(lambda c: xy[c][1])
    rows = []
    for post, g in syn.groupby("post"):
        if len(g) < min_syn or g.pre.nunique() < min_cells:
            continue
        ds = g.s.to_numpy() - g.s.mean()
        v = float((ds ** 2).sum())
        if np.sqrt(v / len(g)) < min_sd:
            continue
        gx, gy = float((ds * (g.x.to_numpy() - g.x.mean())).sum() / v), float((ds * (g.y.to_numpy() - g.y.mean())).sum() / v)
        rows.append(dict(cell=post, gx=gx, gy=gy, len=float(np.hypot(gx, gy)), angle=float(np.degrees(np.arctan2(gy, gx))),
                         n_syn=len(g), n_cells=int(g.pre.nunique())))
    return pd.DataFrame(rows)


def adiff(a, b):
    """signed angular difference a - b in degrees, -180 .. 180"""
    return (np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180


def circ(a_deg):
    a = np.radians(np.asarray(a_deg, float))
    z = np.exp(1j * a).mean()
    return float(np.degrees(np.angle(z))), float(abs(z))


def summarize(O, by="kind"):
    rows = []
    for (pair, k), g in O.groupby(["pair", by]):
        m, r = circ(g.angle)
        rows.append(dict(pair=pair, group=k, n=len(g), mean_angle=m, R=r, median_len=float(g.len.median())))
    return pd.DataFrame(rows)


def cmd_fly():
    d = run_dir("fly")
    T = pd.read_parquet(os.path.join(d, "t45_in.parquet"))
    H = pd.read_csv(os.path.join(d, "t45_input_hex.tsv"), sep="\t")
    ax = np.load(os.path.join(d, "columns_fly_axes.npz"))  # my (p, q) -> published hex: hx = pq M^T + t
    Minv = np.linalg.inv(ax["M"])
    pq = (H[["hex1", "hex2"]].to_numpy(float) - ax["t"]) @ Minv.T
    X, Y = CM.hex_to_xy(pq[:, 0], pq[:, 1])
    xy = {int(i): (x, y) for i, x, y in zip(H.id, X, Y)}
    reg = T.post_type.str[:2].map({"T4": "ME", "T5": "LO"})
    E = T[T.reg == reg].groupby(["pre", "post", "pre_type"]).size().reset_index(name="w")
    kinds = dict(zip(T.post, T.post_type))
    comp = components(E, xy)
    O = offsets(comp, kinds)
    S = summarize(O)
    print("fly: receptive-field offsets from published columns, by subtype (angle in the column plane, R = how aligned "
          "the cells of a subtype are, length in columns):")
    print(S.round(2).to_string(index=False))
    for pair in ("Mi9 - Mi4", "Tm9 - Tm1/2/4"):
        s = S[S.pair == pair].set_index("group")
        t = pair[:1] == "M" and "T4" or "T5"
        if all(f"{t}{x}" in s.index for x in "abcd"):
            dd = lambda u, v: abs((s.mean_angle[u] - s.mean_angle[v] + 180) % 360 - 180)  # noqa: E731
            print(f"  {pair}: a vs b {dd(t + 'a', t + 'b'):.0f} deg apart, c vs d {dd(t + 'c', t + 'd'):.0f}, "
                  f"a vs c {dd(t + 'a', t + 'c'):.0f}, a vs d {dd(t + 'a', t + 'd'):.0f}")
    O.to_csv(os.path.join(d, "rf_fly.tsv"), sep="\t", index=False)
    # can the subtype be read from the offset angle alone?
    for pair, t in (("Mi9 - Mi4", "T4"), ("Tm9 - Tm1/2/4", "T5")):
        g = O[O.pair == pair]
        cen = {k: np.radians(circ(h.angle)[0]) for k, h in g.groupby("kind")}
        a = np.radians(g.angle.to_numpy())
        pred = [max(cen, key=lambda k: np.cos(x - cen[k])) for x in a]
        print(f"  {pair}: subtype read from the angle alone (nearest subtype mean): {(np.array(pred) == g.kind.to_numpy()).mean():.0%} "
              f"of {len(g)} cells (chance 25%)")


    # the gradient variant: no type names for the roles, all columnar inputs with a published column
    sp = pd.read_parquet(os.path.join(FT.fig("t4t5"), "fly_input_positions.parquet"))
    sp = sp[sp.axis == "branch"]
    for sets, name in (((("T4", ("Mi1",)), ("T5", ("Tm1", "Tm2", "Tm4", "Tm9"))), "one middle type (Mi1) for T4, all four Tm for T5"),
                       ((("T4", ("Mi1", "Tm3", "Mi4", "Mi9", "C3")), ("T5", ("Tm1", "Tm2", "Tm4", "Tm9"))), "all columnar inputs")):
        print(f"  gradient of home column against position on the dendrite, {name}:")
        for t, types in sets:
            g = sp[sp.type.str.startswith(t) & sp.pre_type.isin(types)]
            G = gradient(pd.DataFrame({"post": g.cell.to_numpy(), "pre": g.pre.to_numpy(), "s": g.s.to_numpy()}), xy)
            G["kind"] = G.cell.map(dict(zip(sp.cell, sp.type)))
            cen = {k: circ(h.angle) for k, h in G.groupby("kind")}
            a_ = np.radians(G.angle.to_numpy())
            pred = [max(cen, key=lambda k: np.cos(x - np.radians(cen[k][0]))) for x in a_]
            dd = lambda u, v: abs(adiff(cen[u][0], cen[v][0]))  # noqa: E731
            print(f"     {t}: {len(G)} cells; " + ", ".join(f"{k} {m:.0f} deg (R {r:.2f})" for k, (m, r) in sorted(cen.items()))
                  + f"; a vs b {dd(t + 'a', t + 'b'):.0f}, c vs d {dd(t + 'c', t + 'd'):.0f}, a vs c {dd(t + 'a', t + 'c'):.0f}; subtype read "
                  f"from the angle {(np.array(pred) == G.kind.to_numpy()).mean():.0%}; length {G.len.median():.2f} columns per dendrite length")
            # against the tip - base offset of the same cell
            O1 = O[O.pair == ("Mi9 - Mi4" if t == "T4" else "Tm9 - Tm1/2/4")].set_index("cell").angle
            both = G[G.cell.isin(O1.index)]
            df = np.abs(adiff(both.angle, O1.reindex(both.cell).to_numpy()))
            print(f"        vs the tip - base offset of the same cell: median difference {np.median(df):.0f} deg, within 45 deg {np.mean(df <= 45):.0%} (n {len(df)})")


def vm_mixture(deg, k, iters=300, seed=0):
    """mixture of k von Mises distributions on angles (degrees), EM. -> (centres deg, weights, kappas, log
    likelihood, responsibilities [n, k])"""
    from scipy.special import i0e
    th = np.radians(np.asarray(deg, float))
    rng = np.random.default_rng(seed)
    best = None
    for start in range(8):
        mu = (rng.uniform(-np.pi, np.pi) + 2 * np.pi * np.arange(k) / k + rng.normal(0, 0.2, k))
        kap, w = np.full(k, 2.0), np.full(k, 1.0 / k)
        for _ in range(iters):
            lp = np.log(w)[None] + kap[None] * (np.cos(th[:, None] - mu[None]) - 1) - np.log(2 * np.pi * i0e(kap))[None]
            mx = lp.max(axis=1, keepdims=True)
            ll = float((mx[:, 0] + np.log(np.exp(lp - mx).sum(axis=1))).sum())
            r = np.exp(lp - mx)
            r /= r.sum(axis=1, keepdims=True)
            n = r.sum(axis=0) + 1e-9
            C, S_ = (r * np.cos(th)[:, None]).sum(0), (r * np.sin(th)[:, None]).sum(0)
            mu = np.arctan2(S_, C)
            R = np.clip(np.hypot(C, S_) / n, 1e-6, 0.98)
            kap = np.clip(R * (2 - R ** 2) / (1 - R ** 2), 0.05, 50)
            w = n / n.sum()
        if best is None or ll > best[3]:
            best = (np.degrees(mu), w, kap, ll, r)
    return best


def joint_mixture(deg, depth, k, iters=400, seed=0):
    """mixture of k groups, each a von Mises direction x a Gaussian lobula-plate depth; EM from several starts
    (depth bands with jitter). -> dict(mu deg, kappa, m depth, sd depth, w, ll, resp [n, k])"""
    from scipy.special import i0e
    th, z = np.radians(np.asarray(deg, float)), np.asarray(depth, float)
    rng = np.random.default_rng(seed)
    best = None
    for start in range(12):
        cuts = np.quantile(z, np.linspace(0, 1, k + 1))
        band = np.clip(np.searchsorted(cuts, z + rng.normal(0, 0.05 * (start > 0), len(z)), side="right") - 1, 0, k - 1)
        r = np.eye(k)[band] * 0.9 + 0.1 / k
        if start >= 6:  # starts from direction sectors instead of depth bands
            sec = ((th + np.pi + rng.uniform(0, 2 * np.pi)) % (2 * np.pi) / (2 * np.pi / k)).astype(int) % k
            r = np.eye(k)[sec] * 0.9 + 0.1 / k
        ll = -np.inf
        for _ in range(iters):
            n = r.sum(axis=0) + 1e-9
            C, S_ = (r * np.cos(th)[:, None]).sum(0), (r * np.sin(th)[:, None]).sum(0)
            mu = np.arctan2(S_, C)
            R = np.clip(np.hypot(C, S_) / n, 1e-6, 0.98)
            kap = np.clip(R * (2 - R ** 2) / (1 - R ** 2), 0.05, 50)
            m = (r * z[:, None]).sum(0) / n
            sd = np.sqrt((r * (z[:, None] - m[None]) ** 2).sum(0) / n) + 0.03
            w = n / n.sum()
            lp = (np.log(w)[None] + kap[None] * (np.cos(th[:, None] - mu[None]) - 1) - np.log(2 * np.pi * i0e(kap))[None]
                  - 0.5 * ((z[:, None] - m[None]) / sd[None]) ** 2 - np.log(sd * np.sqrt(2 * np.pi))[None])
            mx = lp.max(axis=1, keepdims=True)
            ll_new = float((mx[:, 0] + np.log(np.exp(lp - mx).sum(axis=1))).sum())
            r = np.exp(lp - mx)
            r /= r.sum(axis=1, keepdims=True)
            if abs(ll_new - ll) < 1e-6:
                break
            ll = ll_new
        if best is None or ll > best["ll"]:
            best = dict(mu=np.degrees(mu), kappa=kap, m=m, sd=sd, w=w, ll=ll, resp=r)
    return best


def four_directions(O, d):
    """do the T4 fall into groups that each have ONE direction on the chart and ONE lobula-plate depth (the fly's
    four layers, Maisak 2013)? Mixtures of direction x depth groups; BIC picks the number."""
    o = O[(O.type == "T4") & O.c_ang.notna() & O.lop_depth.notna() & (O.lop_depth > -0.1) & (O.lop_depth < 1.1)]
    n = len(o)
    fits = {k: joint_mixture(o.c_ang, o.lop_depth, k) for k in (1, 2, 3, 4, 5, 6)}
    bic = {k: -2 * f["ll"] + (5 * k - 1) * np.log(n) for k, f in fits.items()}
    best = min(bic, key=bic.get)
    print(f"\nT4 (n {n}) as groups with one dendrite direction on the chart and one lobula-plate depth each: BIC "
          f"{dict((k, int(v)) for k, v in bic.items())} -> {best} groups fit best")
    out = None
    for k in sorted({4, best}):
        f = fits[k]
        order = np.argsort(-f["m"])
        lab, conf = f["resp"].argmax(axis=1), f["resp"].max(axis=1)
        rows = []
        for j in order:
            g = o[(lab == j) & (conf >= 0.6)]
            mm, rr = circ(g.c_ang) if len(g) else (np.nan, np.nan)
            rows.append(dict(lop_depth=round(float(f["m"][j]), 2), depth_sd=round(float(f["sd"][j]), 2), direction_deg=round(float(f["mu"][j])),
                             direction_spread_deg=round(float(np.degrees(1 / np.sqrt(f["kappa"][j])))), share=round(float(f["w"][j]), 2),
                             cells_assigned=len(g), R_of_assigned=rr))
        T = pd.DataFrame(rows)
        print(f"   {k} groups, from the lobula side (depth 1) inward:")
        print("   " + T.round(2).to_string(index=False).replace("\n", "\n   "))
        if k == 4:
            T.to_csv(os.path.join(d, "rf_aedes_direction_groups.tsv"), sep="\t", index=False)
            mu = f["mu"][order]
            dd = lambda i, j: abs(adiff(mu[i], mu[j]))  # noqa: E731
            print(f"   angles between the four groups' directions (1 = nearest the lobula): 1 vs 2 {dd(0, 1):.0f} deg, 2 vs 3 {dd(1, 2):.0f}, "
                  f"3 vs 4 {dd(2, 3):.0f}, 1 vs 3 {dd(0, 2):.0f}, 1 vs 4 {dd(0, 3):.0f}, 2 vs 4 {dd(1, 3):.0f} (fly: a vs b 180, c vs d 180, "
                  f"a vs c 90)")
            names = {j: f"group {i + 1} (depth {f['m'][j]:.2f}, {round(float(f['mu'][j]))} deg)" for i, j in enumerate(order)}
            out = (pd.Series([names[j] if c >= 0.6 else "" for j, c in zip(lab, conf)], index=o.index), f, order)
    return out


ROLES = {"T4": {"c06": "tip", "c01": "mid", "c09": "mid"}, "T5": {"c03": "tip", "c04": "tip", "c02": "mid", "c12": "mid"}}
GRAD = {"T4": ("c01", "c09", "c06", "c08"), "T5": ("c02", "c12", "c03", "c04")}
PAIR_NAME = {"T4": "L3-fed (c06) - Mi1-like (c01 + c09)", "T5": "Tm c03 + c04 - Tm c02 + c12"}


def cmd_aedes(run):
    import aedes_map as AM
    d = run_dir(run)
    fm, A, H = AM.load_map(run)
    sp_um = fm.spacing
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
    clu = dict(zip(K.cell.astype("int64"), K.cluster))
    Hd = H[H.method == "distal"]
    xy = {int(c): (u / sp_um, v / sp_um) for c, u, v in zip(Hd.cell, Hd.u, Hd.v)}
    fr = FT.load_aedes(run)
    F = fr["faces"]["ME"]
    T = fr["t45_in"]
    kinds = dict(zip(T.post, T.post_type))
    reg = T.post_type.map({"T4": "ME", "T5": "LO"})
    E = T[T.reg == reg].groupby(["pre", "post"]).size().reset_index(name="w")
    E["pre_type"] = [ROLES[kinds[q]].get(clu.get(p_)) for p_, q in zip(E.pre, E.post)]
    comp = components(E[E.pre_type.notna()], xy).pivot_table(index="post", columns="type", values=["x", "y", "w"])
    rows = {}
    for post in comp.index:
        r = comp.loc[post]
        if r[("w", "tip")] >= MIN_W and r[("w", "mid")] >= MIN_W:
            dx, dy = r[("x", "tip")] - r[("x", "mid")], r[("y", "tip")] - r[("y", "mid")]
            rows[post] = dict(a_len=float(np.hypot(dx, dy)), a_ang=float(np.degrees(np.arctan2(dy, dx))),
                              w_tip=int(r[("w", "tip")]), w_mid=int(r[("w", "mid")]),
                              u=float(r[("x", "mid")]), v=float(r[("y", "mid")]))
    Oa = pd.DataFrame.from_dict(rows, orient="index")
    sp = fr["spos"]
    G = []
    for t in ("T4", "T5"):
        g = sp[(sp.target == t) & sp.cell.map(clu).isin(GRAD[t])]
        G.append(gradient(pd.DataFrame({"post": g.post.to_numpy(), "pre": g.cell.to_numpy(), "s": g.s.to_numpy()}), xy))
    Ob = pd.concat(G).set_index("cell").rename(columns={"len": "b_len", "angle": "b_ang"})[["b_len", "b_ang", "n_syn", "n_cells"]]
    # (c) the T4 dendrite's own branch direction, carried onto the chart
    new2old, D = FT.old_roots(run)
    rows = {}
    t4 = [c for c, k in kinds.items() if k == "T4" and c in new2old.index and new2old[c] in D.index
          and np.isfinite(D.base_x[new2old[c]])]
    Dn = D.loc[[new2old[c] for c in t4]]
    okd = (Dn.blen.fillna(0) > 0).to_numpy()
    base = F.slide(Dn[["base_x", "base_y", "base_z"]].to_numpy(float), AM.REF)
    M = fm.linear(base)
    uvb, _, dist = fm.to_flat(base)
    for i, c in enumerate(t4):
        if not okd[i] or dist[i] > 1.5:
            continue
        f = FT.branch_dir(Dn.iloc[i]) @ M[i]
        rows[c] = dict(c_ang=float(np.degrees(np.arctan2(f[1], f[0]))), c_len=float(np.hypot(*f)),
                       bu=uvb[i, 0] / sp_um, bv=uvb[i, 1] / sp_um)
    Oc = pd.DataFrame.from_dict(rows, orient="index")
    O = pd.DataFrame(index=sorted(kinds)).join(Oa).join(Ob).join(Oc)
    O["type"] = [kinds[c] for c in O.index]
    old = new2old.reindex(O.index)
    O["lop_depth"] = D.depth.reindex(old.to_numpy()).to_numpy()
    O["layer"] = D.layer.reindex(old.to_numpy()).to_numpy()
    O["layer_p"] = D.layer_p.reindex(old.to_numpy()).to_numpy()
    O.index.name = "cell"
    print(f"flat chart: one column = {sp_um:.2f} um; input cells with a home position: {len(xy)}")
    for t in ("T4", "T5"):
        o = O[O.type == t]
        print(f"{t}: {len(o)} cells; (a) offset {PAIR_NAME[t]}: {int(o.a_ang.notna().sum())} (median length "
              f"{o.a_len.median():.2f} columns); (b) gradient: {int(o.b_ang.notna().sum())} (median {o.b_len.median():.2f} columns per "
              f"dendrite length)" + (f"; (c) dendrite direction on the chart: {int(o.c_ang.notna().sum())}" if t == "T4" else ""))
    print("\ndo the measures agree, cell by cell? (median absolute difference; share within 45 degrees - chance 25%; mean "
          "signed difference)")
    for t, x, y, nm in (("T4", "a_ang", "c_ang", "(a) tip - middle offset vs (c) dendrite direction"),
                        ("T4", "b_ang", "c_ang", "(b) gradient vs (c) dendrite direction"),
                        ("T4", "a_ang", "b_ang", "(a) vs (b)"), ("T5", "a_ang", "b_ang", "(a) vs (b)")):
        o = O[(O.type == t) & O[x].notna() & O[y].notna()]
        if x == "a_ang":
            o = o[o.a_len >= 0.3]
        df = adiff(o[x], o[y])
        m, r = circ(df)
        print(f"   {t} {nm}: n {len(o)}, median |difference| {np.median(np.abs(df)):.0f} deg, within 45 deg "
              f"{np.mean(np.abs(df) <= 45):.0%}, mean difference {m:.0f} deg (R {r:.2f})")
    print("\ndirections by lobula-plate layer (2026-11-24 layers; layer_p >= 0.7). n, mean angle on the chart, R (1 = "
          "all cells of the layer point one way), and R of the doubled angle (1 = one axis, either way along it):")
    lay = O[(O.layer_p >= 0.7) & O.layer.notna()]
    for t in ("T4", "T5"):
        for L, g in lay[lay.type == t].groupby("layer"):
            line = f"   {t} layer {int(L)} (depth {g.lop_depth.median():.2f}, n {len(g)}):"
            for col, nm in (("a_ang", "(a)"), ("b_ang", "(b)"), ("c_ang", "(c)")):
                h = g[g[col].notna()]
                if col == "a_ang":
                    h = h[h.a_len >= 0.3]
                if len(h) < 15:
                    continue
                m, r = circ(h[col])
                m2, r2 = circ(2 * h[col])
                line += f"  {nm} n {len(h)} {m:6.0f} deg R {r:.2f} axis R {r2:.2f} |"
            print(line)
    # does the direction of a layer turn across the medulla? thirds of the chart's long axis
    print("\n(c) T4 dendrite direction by layer and by third of the chart's long axis (mean angle, R, n):")
    o = lay[(lay.type == "T4") & lay.c_ang.notna()]
    if len(o):
        o = o.assign(third=pd.qcut(o.bu, 3, labels=["low u", "mid u", "high u"]))
        for L, g in o.groupby("layer"):
            print(f"   layer {int(L)}: " + "; ".join(f"{k} {circ(h.c_ang)[0]:5.0f} deg R {circ(h.c_ang)[1]:.2f} (n {len(h)})"
                                                 for k, h in g.groupby("third", observed=True) if len(h) >= 10))
    grp, fit, order = four_directions(O, d)
    O["direction_group"] = grp.reindex(O.index).fillna("")
    # the independent measures in the same model: each cell's group from its DEPTH alone, then its direction by
    # (a) the offset and (b) the gradient - do they point the way the group's dendrites do?
    m, sd, w, mu = fit["m"][order], fit["sd"][order], fit["w"][order], fit["mu"][order]
    for t, col, nm in (("T4", "b_ang", "(b) gradient"), ("T4", "a_ang", "(a) offset"), ("T5", "b_ang", "(b) gradient"),
                       ("T5", "a_ang", "(a) offset")):
        o = O[(O.type == t) & O[col].notna() & O.lop_depth.notna()]
        if col == "a_ang":
            o = o[o.a_len >= 0.3]
        z = o.lop_depth.to_numpy()
        lp = np.log(w)[None] - 0.5 * ((z[:, None] - m[None]) / sd[None]) ** 2 - np.log(sd)[None]
        g = lp.argmax(axis=1)
        print(f"   {t} {nm}, cells grouped by depth alone: " + "; ".join(
            f"group {j + 1} ({round(float(mu[j]))} deg by dendrites): mean {circ(o[col][g == j])[0]:.0f} deg R {circ(o[col][g == j])[1]:.2f} "
            f"(n {int((g == j).sum())})" for j in range(4) if (g == j).sum() >= 10))
    O.reset_index().to_csv(os.path.join(d, "rf_aedes.tsv"), sep="\t", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73", 4: "#CC79A7", 5: "#0072B2", 6: "#D55E00"}
    fig_ = plt.figure(figsize=(26, 16))
    ax = fig_.add_subplot(2, 1, 1)
    ax.scatter(A.u / sp_um, A.v / sp_um, s=6, c="#cccccc")
    o = lay[(lay.type == "T4") & lay.c_ang.notna()]
    for L, g in o.groupby("layer"):
        th = np.radians(g.c_ang.to_numpy())
        ax.quiver(g.bu, g.bv, np.cos(th), np.sin(th), color=cols.get(int(L), "k"), scale=110, width=0.0016,
                  label=f"lobula-plate layer {int(L)} (n {len(g)})")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title("Aedes T4 dendrite branch directions on the flat medulla chart (units: columns), by lobula-plate layer")
    bins = np.radians(np.arange(-180, 181, 20))
    n = 0
    for t, col, nm in (("T4", "c_ang", "(c) dendrite direction"), ("T4", "a_ang", "(a) L3-fed - Mi1-like offset"),
                       ("T4", "b_ang", "(b) gradient"), ("T5", "a_ang", "(a) Tm c03+c04 - Tm c02+c12 offset"),
                       ("T5", "b_ang", "(b) gradient")):
        n += 1
        axp = fig_.add_subplot(2, 5, 5 + n, projection="polar")
        g0 = lay[(lay.type == t) & lay[col].notna()]
        for L, g in g0.groupby("layer"):
            if len(g) < 15:
                continue
            hh = np.histogram(np.radians(g[col]), bins)[0]
            axp.plot(np.r_[bins[:-1] + np.radians(10), bins[0] + np.radians(10)], np.r_[hh, hh[0]] / hh.sum(),
                     color=cols.get(int(L), "k"), label=f"layer {int(L)}")
        axp.set_title(f"{t} {nm}", fontsize=10)
        axp.set_yticklabels([])
    plt.tight_layout()
    plt.savefig(os.path.join(d, "rf_aedes.png"), dpi=60)
    print("written rf_aedes.tsv, rf_aedes.png")


if __name__ == "__main__":
    if sys.argv[1] == "fly":
        cmd_fly()
    else:
        cmd_aedes(sys.argv[2])
