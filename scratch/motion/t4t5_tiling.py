"""Do the T4 / T5 dendrites of one subtype tile the layer once per column? (to-do item 'T4/T5 base-point tiling per
subtype'; David 2026-12-09: "could we use the putative T4/T5 subtypes ... to identify a column map?")

In the fly each of the four subtypes (a-d) has one T4 and one T5 per column, so the dendrites of ONE subtype form a
mosaic with the column spacing, and the four mosaics interleave. If that holds in Aedes, each subtype is a set of
column anchors of its own, in the medulla (T4) and in the lobula (T5).

Input: the dendrite table of scratch/t4t5/t4t5_layers_dendrites.py (2026-11-24; per cell the dendrite's base, its
centroid, the branch direction and the lobula-plate layer of its axon terminal). Subtype = lobula-plate layer (2-5,
the four main layers of the depth mixture), kept when its probability is >= PMIN. Positions (base and centroid) are
moved onto the dendrite layer's sheet and charted as in ct1_terminals.py (medulla: along the column axis to depth
0.86, chart on all T4 dendrite inputs; lobula: onto the T5 layer, chart on all T5 inputs).
Per type (T4, T5) and subtype:
  mosaic    nearest same-subtype neighbour (um), its regularity (mean / sd), Voronoi-area CV, six neighbours, next to
            the same for all subtypes pooled, for the same NUMBER of cells drawn at random from the pool (what a
            random quarter looks like), and for a ruler: a jittered hexagonal lattice with as many cells missing as
            the census misses
  pairing   between subtypes: share of cells with exactly one cell of the other subtype within PAIR column spacings,
            minus the same after moving the other subtype by 3 spacings (one-to-one = the mosaics share columns)
Fly calibration ('fly'): all T4a / T4b dendrite centroids in ME(R) (neuPrint optic-lobe:v1.1, two queries, cached),
as they are and degraded (cells missing, positions noisy).
RESULTS 2026-12-09. Fly T4a centroids: regularity 4.6 (a random draw 2.2); with 60% of the cells 3.6; with 1.5 um
position noise 2.6-2.7; with 3 um noise 2.0 = random. The pairing between T4a and T4b is ~0 even in the fly (their
centroids are offset and the dendrites span several columns), so pairing says nothing here. Aedes: T4 base 1.65-1.80
and centroid 1.7-1.9 (random 1.7-1.9); T5 base 1.5-1.7, centroid 1.9-2.2 (random 1.7-1.8); 0.4-0.9 cells per column
per layer. So no mosaic per lobula-plate layer for T4, a weak hint for T5 centroids; bases from L2 skeletons (~3 um
nodes) are too coarse for this test, and the lobula-plate layer is only a stand-in for the subtype.
Writes figures/motion/<run>/t4t5_tiling.tsv, t4t5_tiling_pairs.tsv, t4t5_tiling.png (fly: t4t5_tiling_fly.tsv).
Usage: t4t5_tiling.py RUN | fly"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct1_terminals as CT  # noqa: E402
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402
from faab.config import fig  # noqa: E402

PMIN, MIN_IN = 0.7, 40
PAIR = 0.55
COLUMN = {"T4": 5.55, "T5": 5.0}   # um: one column on these sheets (Mi1-like anchors at depth 0.86; lobula from area)
OKABE = {2: "#0072B2", 3: "#E69F00", 4: "#009E73", 5: "#CC79A7"}
X = ["x", "y", "z"]


def stats(uv):
    s = CT.lattice_stats(uv)
    return dict(cells=len(uv), nn_um=s["nn_median_um"], regularity=s["nn_regularity"], area_cv=s["area_cv"],
                six_neighbours=s["six_neighbours"], area_um2=s["area_um2"])


def thinned_ruler(keep, jitter, n=40, seed=0):
    """regularity numbers of a hexagonal lattice with Gaussian jitter (of the spacing) and only `keep` of its points"""
    rng = np.random.default_rng(seed)
    p, q = np.meshgrid(np.arange(n), np.arange(n))
    Hx = np.c_[(p + 0.5 * q).ravel(), (np.sqrt(3) / 2 * q).ravel()] + rng.normal(0, jitter, (n * n, 2))
    s = CT.lattice_stats(Hx[rng.random(len(Hx)) < keep])
    return s["nn_regularity"], s["area_cv"], s["six_neighbours"]


def main(run):
    d = run_dir(run)
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    D = D[D.base_x.notna() & D.layer.isin([2, 3, 4, 5]) & (D.layer_p >= PMIN) & (D.n_den >= MIN_IN)].copy()
    D["layer"] = D.layer.astype(int)
    fr = FT.load_aedes(run)
    F, L, T = fr["faces"]["ME"], fr["lo"], fr["t45_in"]
    rng = np.random.default_rng(0)
    rows, prow, panels = [], [], []
    for typ, reg in (("T4", "ME"), ("T5", "LO")):
        g = D[D.type == typ].copy()
        b = T[(T.reg == reg) & (T.post_type == typ)][X].to_numpy(float)
        b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
        if reg == "ME":
            proj = lambda P: CT.slide(F, P, 0.86)  # noqa: E731
        else:
            proj = lambda P: CT.to_layer(L, P, -1.5)  # noqa: E731
        fm = CT.build_chart(proj(b))
        sp = COLUMN[typ]
        print(f"\n==== {typ} ({reg}): {len(g):,} cells with a dendrite base, a lobula-plate layer (p >= {PMIN}) and >= "
              f"{MIN_IN} dendrite inputs; one column on this sheet ~{sp} um")
        for what, cols in (("base", ["base_x", "base_y", "base_z"]), ("centroid", ["cen_x", "cen_y", "cen_z"])):
            P = proj(g[cols].to_numpy(float))
            _, uv, on = CT.chart(P, fm)
            g[f"{what}_u"], g[f"{what}_v"] = np.where(on, uv[:, 0], np.nan), np.where(on, uv[:, 1], np.nan)
            h = g[on]
            pool = h[[f"{what}_u", f"{what}_v"]].to_numpy(float)
            sa = stats(pool)
            print(f"  dendrite {what}: {len(h):,} on the chart; all subtypes pooled: nearest neighbour {sa['nn_um']:.2f} um, "
                  f"regularity {sa['regularity']:.1f}, area per cell {sa['area_um2']:.1f} um2 -> "
                  f"{sa['area_um2'] and (np.sqrt(3) / 2 * sp ** 2) / sa['area_um2']:.1f} cells per column")
            for lay, k in h.groupby("layer"):
                uvk = k[[f"{what}_u", f"{what}_v"]].to_numpy(float)
                s = stats(uvk)
                rnd = [stats(pool[rng.choice(len(pool), len(uvk), replace=False)]) for _ in range(20)]
                per_col = (np.sqrt(3) / 2 * sp ** 2) / s["area_um2"]
                rul = thinned_ruler(min(per_col, 1.0), 0.15)
                rows.append(dict(type=typ, position=what, layer=lay, **s, cells_per_column=per_col,
                                 random_regularity=float(np.mean([r["regularity"] for r in rnd])),
                                 random_nn_um=float(np.mean([r["nn_um"] for r in rnd])),
                                 random_area_cv=float(np.mean([r["area_cv"] for r in rnd])),
                                 lattice_regularity=rul[0], lattice_area_cv=rul[1]))
            # pairing between subtypes
            for la, ka in h.groupby("layer"):
                ta = cKDTree(ka[[f"{what}_u", f"{what}_v"]].to_numpy(float))
                for lb, kb in h.groupby("layer"):
                    if la == lb:
                        continue
                    Q = kb[[f"{what}_u", f"{what}_v"]].to_numpy(float)

                    def one(V):
                        dd = ta.query(V, k=3)[0]
                        ins = dd[:, 2] < 1.8 * sp
                        cnt = np.array([len(x) for x in ta.query_ball_point(V[ins], PAIR * sp)])
                        return (float((cnt == 1).mean()), float(np.median(dd[ins, 0]))) if len(cnt) else (np.nan, np.nan)

                    o = one(Q)
                    mv = [one(Q + 3 * sp * np.array([np.cos(a_), np.sin(a_)])) for a_ in np.arange(12) * np.pi / 6]
                    prow.append(dict(type=typ, position=what, ref_layer=la, layer=lb, exactly_one=o[0],
                                     moved_exactly_one=float(np.nanmean([m[0] for m in mv])), to_ref_um=o[1],
                                     moved_to_ref_um=float(np.nanmean([m[1] for m in mv]))))
        panels.append((typ, reg, g, sp))
    R, Pp = pd.DataFrame(rows), pd.DataFrame(prow)
    Pp["gain"] = Pp.exactly_one - Pp.moved_exactly_one
    R.to_csv(os.path.join(d, "t4t5_tiling.tsv"), sep="\t", index=False)
    Pp.to_csv(os.path.join(d, "t4t5_tiling_pairs.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    print("\nmosaic of each subtype (lobula-plate layer); 'random' = as many cells drawn from all subtypes; 'lattice' = a "
          "hexagonal lattice, jitter 0.15, thinned to the same cells per column:")
    print(R.round(2).to_string(index=False))
    print("\npairing between subtypes (gain = share with exactly one cell of the reference layer within "
          f"{PAIR} columns, minus the same after moving):")
    for (typ, what), k in Pp.groupby(["type", "position"]):
        print(f"  {typ}, dendrite {what}: median gain {k.gain.median():+.2f}; distance to the nearest cell of another layer "
              f"{k.to_ref_um.median():.2f} um (moved {k.moved_to_ref_um.median():.2f})")
        print(k.pivot(index="layer", columns="ref_layer", values="gain").round(2).to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(2, 2, figsize=(26, 20))
    for i, (typ, reg, g, sp) in enumerate(panels):
        h = g[g.base_u.notna()]
        c0 = np.array([h.base_u.median(), h.base_v.median()])
        for j, zoom in enumerate((False, True)):
            a = ax[i, j]
            for lay, k in h.groupby("layer"):
                a.scatter(k.base_u, k.base_v, s=14 if not zoom else 60, c=OKABE[lay], lw=0, label=f"lobula-plate layer {lay}: {len(k)}")
            a.set_aspect("equal")
            if zoom:
                a.set_xlim(c0[0] - 30, c0[0] + 30)
                a.set_ylim(c0[1] - 30, c0[1] + 30)
                a.set_title(f"{typ} dendrite bases, the central 60 um (one column ~{sp} um)")
            else:
                a.set_title(f"{typ} dendrite bases on the flattened {'medulla' if reg == 'ME' else 'lobula'} layer, by lobula-plate layer; um")
                a.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "t4t5_tiling.png"), dpi=60)
    print(f"\nwritten t4t5_tiling.tsv, t4t5_tiling_pairs.tsv, t4t5_tiling.png in {d}")


def fly():
    """the same measurement where the answer is known: all fly T4a and T4b dendrites (centroid of a cell's input
    sites in ME(R); one T4a and one T4b per column), as they are, and degraded the way the Aedes data are (cells
    missing, positions noisy)"""
    d = run_dir("fly")
    p = os.path.join(d, "t4ab_me_posts.parquet")
    if not os.path.exists(p):
        import time
        from neuprint import NeuronCriteria as NC, SynapseCriteria as SC, fetch_synapses
        from faab.clients.neuprint import OPTIC_LOBE, client
        c = client(OPTIC_LOBE)
        parts = []
        for t in ("T4a", "T4b"):
            time.sleep(0.5)
            s = fetch_synapses(NC(type=t), SC(rois=["ME(R)"], type="post"), client=c)
            parts.append(pd.DataFrame({"cell": s.bodyId.to_numpy(), "type": t, "x": s.x.to_numpy() * 0.008,
                                       "y": s.y.to_numpy() * 0.008, "z": s.z.to_numpy() * 0.008}))
        pd.concat(parts).to_parquet(p, index=False)
    S = pd.read_parquet(p)
    F = FT.fly_faces()["ME"]
    d0 = float(np.median(F.depth(S[X].to_numpy(float)[::50])[0]))
    P = CT.slide(F, S[X].to_numpy(float), d0)
    S = S.assign(sx=P[:, 0], sy=P[:, 1], sz=P[:, 2])
    n = S.groupby("cell").size()
    C = S[S.cell.isin(n.index[n >= MIN_IN])].groupby(["cell", "type"])[["sx", "sy", "sz"]].mean().reset_index()
    rng = np.random.default_rng(0)
    fm = CT.build_chart(P[rng.choice(len(P), 60000, replace=False)])
    _, uv, on = CT.chart(C[["sx", "sy", "sz"]].to_numpy(float), fm)
    C = C[on].assign(u=uv[on, 0], v=uv[on, 1])
    sp = 6.6
    print(f"fly: {len(C):,} T4a / T4b dendrites with >= {MIN_IN} inputs in ME(R), sheet depth {d0:.2f}; one column ~{sp} um")
    rows = []
    A, B = C[C.type == "T4a"][["u", "v"]].to_numpy(float), C[C.type == "T4b"][["u", "v"]].to_numpy(float)
    for keep, noise in ((1.0, 0.0), (1.0, 1.5), (1.0, 3.0), (0.6, 0.0), (0.6, 1.5), (0.6, 3.0), (0.4, 3.0)):
        a = A[rng.random(len(A)) < keep]
        a = a + rng.normal(0, max(noise, 1e-9), a.shape) * (noise > 0)
        b = B[rng.random(len(B)) < keep]
        b = b + rng.normal(0, max(noise, 1e-9), b.shape) * (noise > 0)
        s = stats(a)
        pool = np.vstack([a, b])
        rnd = np.mean([stats(pool[rng.choice(len(pool), len(a), replace=False)])["regularity"] for _ in range(10)])
        ta = cKDTree(a)

        def one(V):
            dd = ta.query(V, k=3)[0]
            ins = dd[:, 2] < 1.8 * sp
            cnt = np.array([len(x) for x in ta.query_ball_point(V[ins], PAIR * sp)])
            return float((cnt == 1).mean())

        gain = one(b) - float(np.mean([one(b + 3 * sp * np.array([np.cos(a_), np.sin(a_)])) for a_ in np.arange(12) * np.pi / 6]))
        rows.append(dict(cells_kept=keep, position_noise_um=noise, T4a_cells=len(a), nn_um=s["nn_um"], regularity=s["regularity"],
                         area_cv=s["area_cv"], random_regularity=float(rnd), pairing_gain_T4b_to_T4a=gain))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("fly T4a dendrite centroids (one per column), as they are and degraded; pairing = T4b against T4a:")
    print(R.round(2).to_string(index=False))
    R.to_csv(os.path.join(d, "t4t5_tiling_fly.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "fly":
        fly()
    else:
        main(sys.argv[1])
