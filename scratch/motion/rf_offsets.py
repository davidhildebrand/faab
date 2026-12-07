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
  aedes RUN     the same with the Aedes column map (columns.tsv) and the cell types of hop2_types.tsv; per T4/T5:
                offsets, their angle in the column plane, and the lobula-plate depth of its terminals; then: do the
                directions fall into groups that go with lobula-plate depth (the fly's four layers = four directions,
                Maisak 2013, 10.1038/nature12320)? -> rf_aedes.tsv
Angles: in the planar column frame of faab.columns.hex_to_xy (b1 along 0 degrees, b2 at 60 degrees)."""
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


def cmd_aedes(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    grid = pd.read_csv(os.path.join(d, "columns.tsv"), sep="\t")
    cmap = CM.ColumnMap(grid)
    H = pd.read_csv(os.path.join(d, "hop2_types.tsv"), sep="\t")
    typ = {int(r.cell): r.type for r in H.itertuples() if r.set == "cand" and r.type not in ("unclear", "other")}
    S = fr["sites"]
    S = S[S.cell.isin(typ) & (S.reg == "ME")]
    col, pq, frac, dist = cmap.assign(S[["x", "y", "z"]].to_numpy(float))
    Sx = S.assign(pf=frac[:, 0], qf=frac[:, 1])[col >= 0]
    home = Sx.groupby("cell")[["pf", "qf"]].mean()
    n_on = Sx.groupby("cell").size()
    home = home[n_on >= 8]
    X, Y = CM.hex_to_xy(home.pf.to_numpy(), home.qf.to_numpy())
    xy = {int(c): (x, y) for c, x, y in zip(home.index, X, Y)}
    print(f"input cells with a home column: {len(xy)} of {len(typ)} typed")
    T = fr["t45_in"]
    reg = T.post_type.map({"T4": "ME", "T5": "LO"})
    E = T[T.reg == reg].groupby(["pre", "post"]).size().reset_index(name="w")
    E["pre_type"] = E.pre.map(typ)
    E = E[E.pre_type.notna()]
    kinds = dict(zip(T.post, T.post_type))
    comp = components(E, xy)
    O = offsets(comp, kinds)
    # lobula-plate depth of each T4/T5's terminals (0 = the face toward the lobula)
    To = fr["t45_out"]
    lop = To[To.reg == "LOP"]
    dep = fr["faces"]["LOP"].depth(lop[["x", "y", "z"]].to_numpy(float))[0]
    lop_depth = pd.Series(dep, index=lop.pre.to_numpy()).groupby(level=0).median()
    O["lop_depth"] = O.cell.map(lop_depth)
    O.to_csv(os.path.join(d, "rf_aedes.tsv"), sep="\t", index=False)
    print(f"T4/T5 with an offset: {O.groupby('pair').cell.nunique().to_dict()}")
    print(summarize(O.assign(kind=O.kind)).round(2).to_string(index=False))
    for pair, g in O.groupby("pair"):
        g = g[g.lop_depth.notna() & (g.len >= 0.3)]
        if len(g) < 40:
            continue
        g = g.assign(band=pd.qcut(g.lop_depth, 4, labels=["1 (lobula side)", "2", "3", "4 (far side)"]))
        print(f"\n{pair}: direction by lobula-plate depth quarter (n, mean angle, R, median length in columns):")
        for b, h in g.groupby("band", observed=True):
            m, r = circ(h.angle)
            m2, r2 = circ(2 * h.angle)  # axial: is there one AXIS (two opposite directions)?
            print(f"   {b:16s} n {len(h):4d}  mean {m:7.1f} deg  R {r:.2f}  axis {m2 / 2:6.1f} deg  axial R {r2:.2f}  "
                  f"len {h.len.median():.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "fly":
        cmd_fly()
    else:
        cmd_aedes(sys.argv[2])
