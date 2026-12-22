"""Could the Aedes Mi1-like cells miss a lattice only because some are missing (not yet proofread, under the
>= 100 medulla-site cut, or put in another shape cluster) or split into pieces? (David 2026-12-22)

Same statistics for the real anchors (figures/motion/<run>/flat_anchors.tsv, flat-chart u, v in um) and for
simulated sheets: a hexagonal lattice with Gaussian position jitter (calibrated so the Voronoi-area CV = the fly
Mi1's 0.14), then a fraction of points REMOVED (missing cells) and a fraction SPLIT (a fragment's second piece
0.2-0.6 spacings away). Statistics (faab.columns.FlatMap conventions): interior Voronoi-area CV, nearest-neighbour
regularity (mean / sd of nn distance), share with a neighbour closer than 0.3 spacings (split pieces), share with
area > 1.6 x the median (a missing neighbour), spacing from the median area. Network-free.
Usage: mi1_missing_sim.py RUN   (e.g. 20261206)"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree

from faab.config import fig


def stats(uv):
    uv = np.asarray(uv, float)
    nn = cKDTree(uv).query(uv, k=2)[0][:, 1]
    vor = Voronoi(uv)
    lim = 4.0 * np.median(nn)
    area = np.full(len(uv), np.nan)
    for i, r in enumerate(vor.point_region):
        reg = vor.regions[r]
        if not reg or -1 in reg:
            continue
        V = vor.vertices[reg]
        if np.abs(V - uv[i]).max() > lim:
            continue
        x, y = V[:, 0], V[:, 1]
        area[i] = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    a = area[~np.isnan(area)]
    # drop the outer ring: cells whose Voronoi region touches the hull are inflated
    med = np.median(a)
    sp = np.sqrt(med / (np.sqrt(3) / 2))
    d = nn / sp
    return dict(n=len(uv), area_cv=a.std() / a.mean(), regularity=d.mean() / d.std(), nn_lt_0p3=(d < 0.3).mean(),
                big_area=(a > 1.6 * med).mean(), spacing=sp)


def hex_sheet(rng, n_side, jitter, remove, split):
    ij = np.array(list(itertools.product(range(n_side), range(n_side))), float)
    P = np.c_[ij[:, 0] + 0.5 * (ij[:, 1] % 2), ij[:, 1] * np.sqrt(3) / 2]
    P = P + rng.normal(0, jitter, P.shape)
    keep = rng.random(len(P)) >= remove
    P = P[keep]
    s = rng.random(len(P)) < split
    ang = rng.uniform(0, 2 * np.pi, s.sum())
    r = rng.uniform(0.2, 0.6, s.sum())
    extra = P[s] + np.c_[r * np.cos(ang), r * np.sin(ang)]
    return np.vstack([P, extra])


def main(run):
    rng = np.random.default_rng(20261222)
    A = pd.read_csv(fig(f"motion/{run}/flat_anchors.tsv"), sep="\t")
    real = stats(A[["u", "v"]].to_numpy(float))
    print("Aedes Mi1-like anchors:", {k: round(v, 3) for k, v in real.items()})
    # calibrate jitter to the fly Mi1 (area CV 0.14)
    cal = []
    for j in np.arange(0.02, 0.2, 0.01):
        st = [stats(hex_sheet(rng, 30, j, 0, 0)) for _ in range(3)]
        cal.append((j, np.mean([s["area_cv"] for s in st]), np.mean([s["regularity"] for s in st])))
    j_fly = min(cal, key=lambda c: abs(c[1] - 0.14))
    print(f"fly-like jitter {j_fly[0]:.2f} spacings: area CV {j_fly[1]:.3f}, regularity {j_fly[2]:.2f} (fly Mi1 0.14, 8.6)")
    rows = []
    for jit, rem, spl in itertools.product([j_fly[0], 0.15, 0.2, 0.25], [0, 0.1, 0.2, 0.3, 0.4, 0.5],
                                           [0, 0.05, 0.1, 0.2]):
        st = [stats(hex_sheet(rng, 30, jit, rem, spl)) for _ in range(4)]
        rows.append(dict(jitter=round(jit, 2), removed=rem, split=spl,
                         **{k: float(np.mean([s[k] for s in st])) for k in ("area_cv", "regularity", "nn_lt_0p3",
                                                                            "big_area")},
                         spacing_vs_true=float(np.mean([s["spacing"] for s in st]))))
    S = pd.DataFrame(rows)
    # distance to the real statistics (scaled by a rough spread of each)
    S["misfit"] = (np.abs(S.area_cv - real["area_cv"]) / 0.05 + np.abs(S.regularity - real["regularity"]) / 0.8
                   + np.abs(S.nn_lt_0p3 - real["nn_lt_0p3"]) / 0.02 + np.abs(S.big_area - real["big_area"]) / 0.03)
    S = S.sort_values("misfit")
    out = fig(f"motion/{run}/mi1_missing_sim.tsv")
    S.to_csv(out, sep="\t", index=False)
    pd.set_option("display.width", 200)
    print("\nbest-matching simulated sheets (spacing_vs_true = apparent spacing / true lattice spacing):")
    print(S.head(12).round(3).to_string(index=False))
    print("\nremoval only, fly jitter:")
    print(S[(S.jitter == round(j_fly[0], 2)) & (S.split == 0)].sort_values("removed").round(3).to_string(index=False))
    print("\njitter only:")
    print(S[(S.removed == 0) & (S.split == 0)].sort_values("jitter").round(3).to_string(index=False))
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1])
