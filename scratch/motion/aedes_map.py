"""The Aedes medulla map (#1 of the motion-literature plan on the Aedes side; David 2026-12-07: "Go ahead with the
Aedes clustering and column grid"). Network-free.

Why not a hexagonal grid as in the fly: the grid of columns_build.py needs one anchor cell per column on a regular
lattice. The Aedes anchor type (the Mi1-like cluster of aedes_cluster.py: medulla-only, the largest T4 input, a
mosaic with no two cells closer than 2 um) is about one per column in NUMBER (area per cell 36 um2, like the lamina
terminals' lattice), but its cells do not sit on a lattice: Voronoi-area CV 0.34 against 0.14 for the fly's Mi1,
nearest-neighbour regularity 4.4 against 8.6, and region growing places only half of them with 161 site conflicts.
Each L5 terminal feeds 2-3 of them. So positions are kept CONTINUOUS:

  reference surface   every synapse site is slid along its local column axis (features.AxisFrame.slide) to medulla
                      depth REF (0.3, where the lamina inputs arrive)
  home position       of a cell = the median of its slid sites from the distal half of the medulla (its input arbor
                      for the columnar cells; 'all' = all its medulla sites when it has < 10 distal ones)
  flat chart          faab.columns.FlatMap of the anchors' home positions: (u, v) in um along the sheet; one 'column'
                      = FlatMap.spacing (the hexagon side for the anchors' median Voronoi area)
  unit                the nearest anchor (the Voronoi cell a position falls in), for per-column counts

Writes figures/motion/<run>/flat_anchors.tsv, home_positions.tsv, flat_map.png.
Usage: aedes_map.py RUN"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab import columns as CM  # noqa: E402

REF = 0.3
MIN_DISTAL = 10
OKABE = {"anchor": "#000000", "c02": "#E69F00", "c12": "#E69F00", "c03": "#56B4E9", "c04": "#0072B2", "c06": "#CC79A7",
         "L3": "#009E73", "L5": "#D55E00"}


def load_map(run):
    """(FlatMap, anchors table, home positions table) of a run"""
    d = run_dir(run)
    A = pd.read_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t")
    H = pd.read_csv(os.path.join(d, "home_positions.tsv"), sep="\t")
    return CM.FlatMap(A[["x", "y", "z"]].to_numpy(float), uv=A[["u", "v"]].to_numpy(float)), A, H


def main(run):
    d = run_dir(run)
    fr = FT.load_aedes(run)
    F = fr["faces"]["ME"]
    C = fr["cells"]
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t")
    K["cell"] = K.cell.astype("int64")
    grp = dict(zip(K.cell, K.cluster))
    for r in C.itertuples():
        if r.set == "LMC" and str(r.label)[:2] in ("L1", "L2", "L3", "L4", "L5"):
            grp[int(r.id)] = str(r.label)[:2]
        elif r.set == "PR" and r.label in ("R7", "R8"):
            grp[int(r.id)] = r.label
    S = fr["sites"]
    g = S[S.cell.isin(grp) & (S.reg == "ME") & S.depth.notna()]
    P = F.slide(g[["x", "y", "z"]].to_numpy(float), REF)
    g = g.assign(sx=P[:, 0], sy=P[:, 1], sz=P[:, 2], distal=(g.depth < 0.5).to_numpy())
    rows = []
    for c, h in g.groupby("cell"):
        hd = h[h.distal]
        use, how = (hd, "distal") if len(hd) >= MIN_DISTAL else (h, "all")
        if len(use) < MIN_DISTAL:
            continue
        m = use[["sx", "sy", "sz"]].median().to_numpy(float)
        rows.append(dict(cell=c, group=grp[c], method=how, n=len(use), x=m[0], y=m[1], z=m[2]))
    H = pd.DataFrame(rows)
    anchors = set(K.cell[K.anchor])
    A = H[H.cell.isin(anchors)].reset_index(drop=True)
    fm = CM.FlatMap(A[["x", "y", "z"]].to_numpy(float))
    iso = fm.isometry()
    A["u"], A["v"], A["area"] = fm.uv[:, 0], fm.uv[:, 1], fm.area
    Tu, Tv = fm.tangents()
    A[["tux", "tuy", "tuz"]], A[["tvx", "tvy", "tvz"]] = Tu, Tv
    ar = A.area.dropna()
    print(f"anchors: {len(A)} cells; flat chart: distance ratio flat / 3D for neighbours {iso[0][0]:.3f} (5-95% "
          f"{iso[0][1]:.2f}-{iso[0][2]:.2f}), for pairs 8-12 columns apart {iso[1][0]:.3f} ({iso[1][1]:.2f}-{iso[1][2]:.2f})")
    print(f"one column = {fm.spacing:.2f} um (median area per anchor {ar.median():.1f} um2, CV {ar.std() / ar.mean():.2f}); "
          f"sheet area covered {ar.sum():.0f} um2 by {len(ar)} interior anchors; cells with > 1.6 x the median area (a "
          f"missing neighbour): {(ar > 1.6 * ar.median()).mean():.0%}; extent u {A.u.min():.0f}..{A.u.max():.0f}, v "
          f"{A.v.min():.0f}..{A.v.max():.0f} um")
    uv, unit, dist = fm.to_flat(H[["x", "y", "z"]].to_numpy(float))
    H["u"], H["v"] = uv[:, 0], uv[:, 1]
    H["unit"], H["unit_dist"] = A.cell.to_numpy()[unit], dist
    A.to_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t", index=False)
    H.to_csv(os.path.join(d, "home_positions.tsv"), sep="\t", index=False)
    from scipy.spatial import cKDTree
    rows = []
    for k, h in H.groupby("group"):
        if len(h) < 30:
            continue
        Q = h[["u", "v"]].to_numpy(float)
        dd = cKDTree(Q).query(Q, k=2)[0][:, 1] / fm.spacing
        per_unit = h.groupby("unit").size()
        rows.append(dict(group=k, cells=len(h), distal=float((h.method == "distal").mean()), nn_columns=float(np.median(dd)),
                         regularity=float(dd.mean() / dd.std()), closer_than_0p3=float((dd < 0.3).mean()),
                         units_with_one=int((per_unit == 1).sum()), units_with_two_plus=int((per_unit >= 2).sum()),
                         dist_to_unit=float(h.unit_dist.median())))
    pd.set_option("display.width", 250)
    print("home positions by group (nn = nearest same-group neighbour, in columns; unit = the anchor whose Voronoi "
          "cell holds the position):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import Voronoi, voronoi_plot_2d
    fig, ax = plt.subplots(1, 2, figsize=(26, 11))
    voronoi_plot_2d(Voronoi(A[["u", "v"]].to_numpy(float)), ax=ax[0], show_points=False, show_vertices=False,
                    line_colors="#bbbbbb", line_width=0.6)
    sc = ax[0].scatter(A.u, A.v, c=A.area, s=22, cmap="viridis", vmin=15, vmax=70)
    plt.colorbar(sc, ax=ax[0], label="area per anchor (um2)", shrink=0.6)
    ax[0].set_title(f"Aedes right medulla, flat chart: {len(A)} Mi1-like anchor cells (one column = {fm.spacing:.2f} um)")
    voronoi_plot_2d(Voronoi(A[["u", "v"]].to_numpy(float)), ax=ax[1], show_points=False, show_vertices=False,
                    line_colors="#dddddd", line_width=0.5)
    for k, lab, mk in (("c02", "Tm, main T5 input (c02 + c12)", "s"), ("c03", "Tm, tip-side T5 input (c03)", "^"),
                       ("c04", "Tm, tip-side T5 input (c04)", "v"), ("c06", "L3-fed, T4 tips (c06)", "D"),
                       ("L3", "L3 terminals (labeled part of the eye)", "P"), ("L5", "L5 terminals", "*")):
        h = H[H.group.isin([k, "c12"] if k == "c02" else [k])]
        ax[1].scatter(h.u, h.v, s=16, c=OKABE[k], marker=mk, label=f"{lab}: {len(h)}", alpha=0.8)
    ax[1].legend(fontsize=10, loc="upper right")
    ax[1].set_title("home positions of the other columnar groups on the same chart (um)")
    for a in ax:
        a.set_aspect("equal")
        a.set_xlim(A.u.min() - 8, A.u.max() + 8)
        a.set_ylim(A.v.min() - 8, A.v.max() + 8)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "flat_map.png"), dpi=70)
    print("written flat_anchors.tsv, home_positions.tsv, flat_map.png")


if __name__ == "__main__":
    main(sys.argv[1])
