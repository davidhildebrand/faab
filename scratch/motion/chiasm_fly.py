"""Does the FLY's second optic chiasm show rows? (David 2026-12-10: "In Drosophila the chiasm actually shows rows?")
The classical account (large flies; Braitenberg 1970, as cited in Sinakevitch et al. 2003): the fibers from the
medulla to the lobula CROSS (the horizontal order of the columns is reversed), those to the lobula plate run as
UNCROSSED sheets. Tested here on the male optic lobe (neuPrint optic-lobe:v1.1) with skeletons of the cells of ~50
neighbouring columns, each with a known column (hex1, hex2):
  Tm   Tm1 / Tm2 / Tm9 / Tm20, medulla -> lobula (cached by trunks.py fly_fetch; no network)
  T4   T4a / T4b, medulla -> lobula plate, the fibers cut in Aedes by chiasm_patch.py (fetch_t4: ~110 skeletons from
       neuPrint, one at a time; column = the Mi1 home nearest to the dendrite)
Planes across the fibers from the medulla's proximal face on, every STEP um. In each plane:
  stretch     the map from columns to the section: um of section per column step along the kept direction and along
              the squeezed one (a crossing = the squeezed one passes through 0 and comes back mirrored)
  rows        per row family of the hexagonal lattice (constant hex1, hex2, hex1 + hex2, hex1 - hex2): thickness =
              scatter of a row's fibers around the row's level, along the section direction that separates rows best;
              gap = distance between neighbouring rows' levels; thickness / gap << 0.5 = each row a separate sheet;
              comb = peak / dip of the fibers' separations along that direction (as chiasm_patch.py; 1 = no levels)
The same measures in the medulla (mid-depth) are the reference: the lattice before the chiasm.
  lines       family-free: the strongest set of parallel lines over all directions (trunks.periodic), against the same
              fibers jittered by 3 um
RESULT 2026-12-10: YES, the fly shows rows. From 4 to 20 um past the medulla the Tm fibers lie in sheets 9.9 um
apart (line strength 41-65 against 11 for jittered fibers), stacked along the map direction that is KEPT (6.9 um per
column step all the way); one sheet = one ZIGZAG row of columns (two neighbouring straight rows of hex1 + hex2).
Within a sheet the fibers converge (a row 48 um wide in the medulla is 7 um wide 28 um on, its fibers 0.14 um apart),
cross there (the squeezed direction goes 7.2 -> 0.0 -> -3.7 um per column step: mirrored) and spread again. T4a / T4b
fibers to the lobula plate: the same sheets, 10.0 um apart (strength 31-55 against 11), squeezed to 1.6 um per column
step but NOT crossed (never mirrored) = Braitenberg's uncrossed sheets. Aedes (compare, chiasm_wide.py): bands too,
but ~3 rows of columns each.
Writes figures/motion/fly/chiasm_fly_<set>.tsv, chiasm_fly_<set>.png, chiasm_t4_skels.pkl, and
figures/motion/<run>/chiasm_fly.html (fly against Aedes).
Usage: chiasm_fly.py fetch_t4 | run [RUN]"""
import base64
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trunks as TK  # noqa: E402
from common import run_dir  # noqa: E402

TM = ["Tm1", "Tm2", "Tm9", "Tm20"]
STEP = 4.0
# row families of the hexagonal lattice: straight rows, and ZIGZAG rows (two neighbouring straight rows that interleave)
FAMS = {"hex1": lambda h: h[:, 0], "hex2": lambda h: h[:, 1], "hex1 + hex2": lambda h: h[:, 0] + h[:, 1], "hex1 - hex2": lambda h: h[:, 0] - h[:, 1],
        "zigzag hex1 + hex2 (a)": lambda h: np.floor((h[:, 0] + h[:, 1]) / 2), "zigzag hex1 + hex2 (b)": lambda h: np.floor((h[:, 0] + h[:, 1] + 1) / 2),
        "zigzag hex1 - hex2 (a)": lambda h: np.floor((h[:, 0] - h[:, 1]) / 2), "zigzag hex1 - hex2 (b)": lambda h: np.floor((h[:, 0] - h[:, 1] + 1) / 2)}


def lines(Q, lam=np.arange(2.0, 14.01, 0.1), sigma=3.0, n_null=200):
    """family-free: the strongest pattern of parallel lines in the points Q (TK.periodic): (period um, direction deg
    of the stacking, strength, the jittered points' 95th percentile, share of jittered draws as strong)"""
    return TK.periodic(Q, lam=lam, n_null=n_null, sigma=sigma)[:5]
X = ["x", "y", "z"]


def t4_cells():
    """T4a / T4b cells with their dendrite within FLY_R of the patch centre: DataFrame cell, type, hex1, hex2"""
    import ct1_terminals as CT
    d = run_dir("fly")
    F, H = TK.fly_homes()
    c0 = np.asarray(pickle.load(open(os.path.join(d, "trunk_skels.pkl"), "rb"))["centre"], float)
    P = pd.read_parquet(os.path.join(d, "t4ab_me_posts.parquet"))
    n = P.groupby("cell").size()
    P = P[P.cell.isin(n.index[n >= 30])]
    S = CT.slide(F, P[X].to_numpy(float), 0.5)
    C = P.assign(sx=S[:, 0], sy=S[:, 1], sz=S[:, 2]).groupby("cell").agg(type=("type", "first"), x=("sx", "median"), y=("sy", "median"), z=("sz", "median"))
    C = C[np.linalg.norm(C[X].to_numpy(float) - c0, axis=1) <= TK.FLY_R]
    mi = H[H.type == "Mi1"]
    dd, j = cKDTree(mi[X].to_numpy(float)).query(C[X].to_numpy(float))
    C["hex1"], C["hex2"], C["to_mi1_um"] = mi.hex1.to_numpy()[j], mi.hex2.to_numpy()[j], dd
    return C.reset_index()


def fetch_t4():
    from fly_gather import PAUSE, nc
    d = run_dir("fly")
    p = os.path.join(d, "chiasm_t4_skels.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {"skel": {}}
    C = t4_cells()
    cache["cells"] = C
    print(f"fly T4a / T4b with the dendrite within {TK.FLY_R:.0f} um of the patch centre: {len(C)} ({C.type.value_counts().to_dict()}); "
          f"dendrite centre to the nearest Mi1 home {C.to_mi1_um.median():.2f} um")
    c = nc()
    todo = [int(i) for i in C.cell if int(i) not in cache["skel"]]
    for k, i in enumerate(todo):
        time.sleep(max(PAUSE, 1.0))
        try:
            s = c.fetch_skeleton(i, format="pandas")
            cache["skel"][i] = pd.DataFrame({"node": s.rowId.to_numpy(), "parent": s.link.to_numpy(), "x": s.x.to_numpy() * TK.FLY_NM,
                                             "y": s.y.to_numpy() * TK.FLY_NM, "z": s.z.to_numpy() * TK.FLY_NM, "radius": s.radius.to_numpy() * TK.FLY_NM})
        except Exception as e:
            print(f"  skeleton {i} failed: {str(e)[:80]}", flush=True)
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            print(f"  skeletons {k + 1} / {len(todo)}", flush=True)
            pickle.dump(cache, open(p, "wb"))
    pickle.dump(cache, open(p, "wb"))
    print(f"  cached {p} ({len(cache['skel'])} skeletons)")


def crossings(skels, c0, u, t):
    """every crossing of every skeleton with the plane (x - c0) . u = t: id, point (3), radius"""
    rows = []
    for cell, sk in skels.items():
        N = sk[X].to_numpy(float)
        idx = pd.Series(np.arange(len(sk)), index=sk.node.to_numpy())
        par = idx.reindex(sk.parent.to_numpy()).to_numpy()
        ok = ~np.isnan(par)
        i, j = np.where(ok)[0], par[ok].astype(int)
        hh = (N - c0) @ u - t
        for k in np.where(hh[i] * hh[j] < 0)[0]:
            f = hh[i[k]] / (hh[i[k]] - hh[j[k]])
            pt = N[i[k]] + f * (N[j[k]] - N[i[k]])
            rows.append((int(cell), pt[0], pt[1], pt[2], 0.5 * (sk.radius.to_numpy()[i[k]] + sk.radius.to_numpy()[j[k]])))
    return pd.DataFrame(rows, columns=["id", "x", "y", "z", "radius"])


def comb(v, top=None, step=0.1):
    """peak / dip of the pairwise separations of v (1 = no levels), and where the peak is"""
    top = top or min(8.0, 0.6 * np.ptp(v))
    dd = np.abs(v[:, None] - v[None, :])[np.triu_indices(len(v), 1)]
    h, ed = np.histogram(dd, bins=np.arange(0, top + step, step))
    hs = gaussian_filter1d(h.astype(float), 1.5)
    ctr = 0.5 * (ed[1:] + ed[:-1])
    w0 = (ctr > 0.2) & (ctr < 0.5 * top)
    if not w0.any():
        return 1.0, np.nan
    i0 = int(np.argmin(hs[w0])) + int(np.where(w0)[0][0])
    lt = (ctr > ctr[i0]) & (ctr < top - 0.5)
    if not lt.any():
        return 1.0, np.nan
    i1 = int(np.argmax(hs[lt])) + int(np.where(lt)[0][0])
    return float(hs[i1] / max(hs[i0], 1e-9)), float(ctr[i1])


def rows_of(Q, r):
    """Q: fiber positions in a section (n, 2); r: row index per fiber. The section direction that separates the rows
    best (Fisher), and along it: thickness (within-row sd), gap (level change per row), their ratio, the comb;
    and the spacing of a row's fibers ALONG the row (median gap between neighbours of the same row)"""
    rows = [k for k, n in zip(*np.unique(r, return_counts=True)) if n >= 3]
    m = np.isin(r, rows)
    Q, r = Q[m], r[m]
    mu = {k: Q[r == k].mean(axis=0) for k in rows}
    Wn = sum(((Q[r == k] - mu[k]).T @ (Q[r == k] - mu[k])) for k in rows) / len(Q)
    M = np.array([mu[k] for k in r])
    Bt = (M - Q.mean(axis=0)).T @ (M - Q.mean(axis=0)) / len(Q)
    ev, evec = np.linalg.eig(np.linalg.solve(Wn + 1e-6 * np.eye(2), Bt))
    n = np.real(evec[:, int(np.argmax(np.real(ev)))])
    n /= np.linalg.norm(n)
    s = Q @ n
    lev = pd.Series(s).groupby(r).mean()
    thick = float(np.sqrt(np.mean((s - lev.reindex(r).to_numpy()) ** 2)))
    gap = float(abs(np.polyfit(lev.index.to_numpy(float), lev.to_numpy(), 1)[0]))
    along = Q @ np.array([-n[1], n[0]])
    within, width = [], []
    for k in rows:
        a = np.sort(along[r == k])
        within += list(np.diff(a))
        width.append(a[-1] - a[0])
    cb = comb(s)
    return dict(rows=len(rows), fibers=int(m.sum()), thickness_um=thick, gap_um=gap, ratio=thick / gap, comb=cb[0], comb_peak_um=cb[1],
                along_um=float(np.median(within)), row_width_um=float(np.median(width)), angle=float(np.degrees(np.arctan2(n[1], n[0])) % 180), n=n)


def section_stats(Q, hx, label):
    """per row family + the lattice -> section map"""
    A = np.c_[hx, np.ones(len(hx))]
    W, *_ = np.linalg.lstsq(A, Q, rcond=None)
    res = Q - A @ W
    J = W[:2].T                                             # d(section) / d(hex)
    Uj, sv, _ = np.linalg.svd(J)
    ln = lines(Q, n_null=60)
    kept = np.degrees(np.arctan2(Uj[1, 0], Uj[0, 0])) % 180        # section direction along which the map is kept
    off = abs(((ln[1] - kept + 90) % 180) - 90)
    out = []
    for name, f in FAMS.items():
        st = rows_of(Q, f(hx))
        out.append(dict(plane=label, family=name, **{k: v for k, v in st.items() if k != "n"}, n1=st["n"][0], n2=st["n"][1],
                        map_residual_um=float(np.sqrt((res ** 2).sum(axis=1)).mean()), stretch_major=float(sv[0]), stretch_minor=float(sv[1]),
                        handed=float(np.sign(np.linalg.det(J))), nearest_fiber_um=float(np.median(cKDTree(Q).query(Q, k=2)[0][:, 1])),
                        lines_um=ln[0], lines_deg=ln[1], lines_strength=ln[2], lines_null95=ln[3], lines_p=ln[4], lines_off_kept_deg=float(off)))
    return out


def bundle(skels, hexes, F, c0, name, t_max=60.0, max_cross=1):
    """planes across one set of fibers. max_cross: crossings a cell may have in a plane (T4: 2, the fiber from the
    cell body to the dendrite and the axon back to the lobula plate both pass). Returns (table, sections
    {label: (Q, hex, ids)}, the best row family per plane)"""
    E, U = [], []
    for c, sk in skels.items():
        N = sk[X].to_numpy(float)
        dep = F.depth(N)[0]
        out = N[dep > 1.02]
        if len(out) < 10:
            continue
        near = (dep > 0.95) & (dep < 1.05)
        e = N[near].mean(axis=0) if near.any() else out[0]
        far = out[np.argsort(np.linalg.norm(out - e, axis=1))[-max(3, len(out) // 5):]].mean(axis=0)
        E.append(e)
        U.append((far - e) / np.linalg.norm(far - e))
    E, U = np.array(E), np.array(U)
    u = U.mean(axis=0)
    u /= np.linalg.norm(u)
    e0 = E.mean(axis=0)
    a_me = F.normal(c0[None])[0]
    print(f"\nfly {name}: {len(skels)} fibers of {len(hexes.drop_duplicates())} columns; they leave the medulla around um {e0.round(1)} and run on along "
          f"{u.round(2)} ({np.degrees(np.arccos(abs(u @ a_me))):.0f} deg off the medulla's column axis; single fibers "
          f"{np.degrees(np.arccos(np.clip(U @ u, -1, 1))).mean():.0f} deg off their mean)")
    rows, secs = [], {}
    planes = [("medulla, mid-depth", c0, a_me, 0.0)] + [(f"{t:+.0f} um", e0, u, float(t)) for t in np.arange(-8.0, t_max + 0.01, STEP)]
    for label, o, nrm, t in planes:
        Xc = crossings(skels, o, nrm, t)
        if not len(Xc):
            continue
        per = Xc.groupby("id").size()
        once = per.index[per <= max_cross]
        g = Xc[Xc.id.isin(once)]
        if label.startswith("medulla"):
            g = Xc.sort_values("radius", ascending=False).drop_duplicates("id")
        if g.id.nunique() < 0.6 * len(skels):
            print(f"   plane {label}: only {g.id.nunique()} of {len(skels)} cells cross {'once' if max_cross == 1 else f'at most {max_cross} times'}: skipped")
            continue
        b1 = np.cross(nrm, [0, 0, 1.0])
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(nrm, b1)
        P3 = g[X].to_numpy(float) - o
        Q = np.c_[P3 @ b1, P3 @ b2]
        hx = hexes.loc[g.id].to_numpy(float)
        st = section_stats(Q, hx, label)
        for s_ in st:
            s_.update(cross_once=len(once) / len(skels), t=t, set=name)
        rows += st
        secs[label] = (Q, hx, g.id.to_numpy())
    R = pd.DataFrame(rows)
    best = R.loc[R.groupby("plane", sort=False).ratio.idxmin()]
    print("   per plane: the map (um of section per column step, kept x squeezed direction; - = mirrored), and the row family that separates best "
          "(thickness / gap; << 0.5 = separate sheets):")
    for _, b in best.iterrows():
        o = R[(R.plane == b.plane) & (R.family != b.family)]
        print(f"   {b.plane:>18}: {b.fibers:3d} fibers ({b.cross_once:.0%}); map {b.stretch_major:.1f} x {b.handed * b.stretch_minor:+.1f}, residual "
              f"{b.map_residual_um:.2f}; rows of {b.family:<22} thickness {b.thickness_um:.2f}, gap {b.gap_um:.2f}, ratio {b.ratio:.2f} (straight rows "
              + " / ".join(f"{v:.2f}" for v in o[~o.family.str.startswith('zigzag')].ratio) + f"), comb {b.comb:.1f}; row {b.row_width_um:.0f} um wide, fibers "
              f"{b.along_um:.2f} apart | LINES {b.lines_um:.1f} um apart, strength {b.lines_strength:.0f} (jittered 95%: {b.lines_null95:.0f}; p {b.lines_p:.2f}), "
              f"stacked {b.lines_off_kept_deg:.0f} deg off the kept direction")
    return R, secs, best


def figure(R, secs, best, title, path, plt):
    ch = best[~best.plane.str.startswith("medulla") & (best.cross_once >= 0.85) & (best.t >= 0)]
    pick = ["medulla, mid-depth"] if "medulla, mid-depth" in secs else []
    # the row family = the one that the squeezed direction leaves standing (best ratio where the map is most squeezed)
    early = R[R.t.between(4, 20) & ~R.plane.str.startswith("medulla")]
    fam = early.groupby("family").ratio.median().idxmin() if len(early) else best.family.iloc[0]
    for w in (12.0, 20.0, 28.0, 40.0):
        if len(ch) and np.abs(ch.t.to_numpy() - w).min() < 1:
            pick.append(ch.plane.to_numpy()[int(np.argmin(np.abs(ch.t.to_numpy() - w)))])
    fig_, ax = plt.subplots(2, len(pick), figsize=(5.4 * len(pick), 10.4))
    for k, lab in enumerate(pick):
        Q, hx, _ = secs[lab]
        r = FAMS[fam](hx)
        st = R[(R.plane == lab) & (R.family == fam)].iloc[0]
        n = np.array([st.n1, st.n2])
        s, al = Q @ n, Q @ np.array([-n[1], n[0]])
        s, al = s - np.median(s), al - np.median(al)
        q = ax[0, k]
        q.scatter(al, s, c=r, cmap="tab20", s=42, edgecolors="#000000", linewidths=0.3)
        q.set_aspect("equal")
        q.set_xlim(-36, 36)
        q.set_ylim(-36, 36)
        q.set_xlabel("along the rows (um)")
        q.set_ylabel("across the rows (um)")
        where = "MEDULLA (before the chiasm)" if lab.startswith("medulla") else f"{st.t:.0f} um past the medulla"
        q.set_title(f"{where}\n{int(st.fibers)} fibers, color = row of columns\na row is {st.row_width_um:.0f} um wide, {st.thickness_um:.1f} um thick; rows "
                    f"{st.gap_um:.1f} um apart", fontsize=10, loc="left")
        q = ax[1, k]
        bins = np.arange(-36, 36.01, 0.5)
        q.hist(s, bins=bins, color="#0072B2")
        q.set_xlabel("position across the rows (um)")
        q.set_ylabel("fibers per 0.5 um")
        q.set_title(f"row thickness / gap {st.ratio:.2f}; comb {st.comb:.1f} (1 = no levels)", fontsize=10, loc="left")
        for z in (ax[0, k], ax[1, k]):
            z.spines[["top", "right"]].set_visible(False)
    fig_.suptitle(title + f" (rows of constant {fam})", fontsize=13, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(path, dpi=95)
    plt.close(fig_)
    print(f"written {path}")


def compare(run, panels, plt):
    """the family-free line test side by side: fly sections (panels: [(title, Q)]) and the Aedes chiasm patches of
    chiasm_patch.py (census T4 / T5 fibers; gray = every axon-sized profile). Each section is turned so that its
    strongest pattern of parallel lines stacks vertically. Writes figures/motion/<run>/chiasm_fly_vs_aedes.png"""
    from chiasm_patch import AXON
    da = run_dir(run)
    items = [(t, Q, None) for t, Q in panels]
    wide = {}
    if os.path.exists(os.path.join(da, "chiasm_wide_T4.pkl")):
        import chiasm_wide as CW
        wide = CW.sections(run)
    for typ in ("T4", "T5"):
        if typ in wide:                                       # the 60 um section (chiasm_wide.py): the same field size as the fly's
            G, Z = wide[typ]
            items.append((f"AEDES: {typ} fibers on the way to the lobula plate\n(60 um section)", G[["p1", "p2"]].to_numpy(float), Z[["p1", "p2"]].to_numpy(float)))
        else:
            G = pd.read_csv(os.path.join(da, f"chiasm_patch_{typ}_census.tsv"), sep="\t")
            P = pd.read_csv(os.path.join(da, f"chiasm_patch_{typ}.tsv"), sep="\t")
            Z = P[(P.plane == 0.0) & P.area_um2.between(*AXON)]
            items.append((f"AEDES: {typ} fibers on the way to the lobula plate\n(24 um section)", G[["p1", "p2"]].to_numpy(float), Z[["p1", "p2"]].to_numpy(float)))
    fig_, ax = plt.subplots(2, len(items), figsize=(5.3 * len(items), 10.6))
    rows = []
    for k, (ttl, Q, bg) in enumerate(items):
        small = "24 um" in ttl
        ln = lines(Q, lam=np.arange(2.0, 9.01, 0.1) if small else np.arange(3.0, 20.01, 0.1), n_null=300)
        th = np.radians(ln[1])
        n = np.array([np.cos(th), np.sin(th)])
        m = np.array([-n[1], n[0]])
        c = np.median(Q, axis=0)
        s, al = (Q - c) @ n, (Q - c) @ m
        q = ax[0, k]
        if bg is not None:
            q.scatter((bg - c) @ m, (bg - c) @ n, s=5, c="#c8c8c8", lw=0)
        q.scatter(al, s, s=38, c="#0072B2", edgecolors="#000000", linewidths=0.3)
        q.set_aspect("equal")
        lim = max(np.abs(s).max(), np.abs(al).max()) * 1.05
        q.set_xlim(-lim, lim)
        q.set_ylim(-lim, lim)
        q.set_xlabel("along the strongest lines (um)")
        q.set_ylabel("across them (um)")
        q.set_title(f"{ttl}\n{len(Q)} fibers" + (f" (gray: all {len(bg):,} fibers of the section)" if bg is not None else ""), fontsize=10, loc="left")
        q = ax[1, k]
        q.hist(s, bins=np.arange(-lim, lim + 0.01, 0.5), color="#0072B2")
        q.set_xlim(-lim, lim)
        q.set_xlabel("position across the lines (um)")
        q.set_ylabel("fibers per 0.5 um")
        q.set_title(f"strongest lines {ln[0]:.1f} um apart: strength {ln[2]:.0f}\n(the same fibers jittered by 3 um: 95% below {ln[3]:.0f})", fontsize=10, loc="left")
        for z in (ax[0, k], ax[1, k]):
            z.spines[["top", "right"]].set_visible(False)
        rows.append(dict(section=ttl.replace("\n", " "), fibers=len(Q), lines_um=ln[0], strength=ln[2], null95=ln[3], p=ln[4], ratio=ln[2] / ln[3]))
    fig_.suptitle("Do the fibers run in sheets (rows of columns)? Cross-sections, each turned so that its strongest set of parallel lines is horizontal",
                  fontsize=13, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(da, "chiasm_fly_vs_aedes.png")
    plt.savefig(p, dpi=95)
    plt.close(fig_)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(da, "chiasm_fly_vs_aedes.tsv"), sep="\t", index=False)
    print("\nLINE TEST, fly against Aedes (strength / the jittered fibers' 95th percentile; 1 = nothing):")
    print("   " + D.round(2).to_string(index=False).replace("\n", "\n   "))
    print(f"written {p}")
    return p


def main(run=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = run_dir("fly")
    F, H = TK.fly_homes()
    cache = pickle.load(open(os.path.join(d, "trunk_skels.pkl"), "rb"))
    c0 = np.asarray(cache["centre"], float)
    Ht = H[H.cell.isin(list(cache["skel"])) & H.type.isin(TM)].set_index("cell")
    sets = [("Tm", "Tm1 / Tm2 / Tm9 / Tm20, medulla to lobula", {int(c): cache["skel"][int(c)] for c in Ht.index}, Ht[["hex1", "hex2"]], 60.0, 1)]
    p4 = os.path.join(d, "chiasm_t4_skels.pkl")
    if os.path.exists(p4):
        c4 = pickle.load(open(p4, "rb"))
        C = c4["cells"].set_index("cell")
        C = C[C.index.isin(list(c4["skel"]))]
        sets.append(("T4", "T4a / T4b, medulla to lobula plate", {int(c): c4["skel"][int(c)] for c in C.index}, C[["hex1", "hex2"]], 60.0, 2))
    parts, panels = [], []
    for key, long, skels, hexes, t_max, mc in sets:
        R, secs, best = bundle(skels, hexes, F, c0, long, t_max, mc)
        lab = "+12 um" if key == "Tm" else "+16 um"
        if lab in secs:
            panels.append((f"FLY: {long},\n{lab[1:]} past the medulla", secs[lab][0]))
        R.to_csv(os.path.join(d, f"chiasm_fly_{key}.tsv"), sep="\t", index=False)
        p = os.path.join(d, f"chiasm_fly_{key}.png")
        figure(R, secs, best, f"Fly (Drosophila): {long}; {len(skels)} fibers of {len(hexes.drop_duplicates())} neighbouring columns, cut across the fibers", p, plt)
        parts.append(f"<h2>Fly: {long}</h2><img src='data:image/png;base64,{base64.b64encode(open(p, 'rb').read()).decode()}' style='max-width:100%'>")
    if run:
        da = run_dir(run)
        pc = compare(run, panels, plt)
        img = lambda p_: f"<img src='data:image/png;base64,{base64.b64encode(open(p_, 'rb').read()).decode()}' style='max-width:100%'>"   # noqa: E731
        top = ["<h2>1. The same test on the fly and on Aedes</h2><p>Blue: the sampled fibers (fly: cells with a published column; Aedes: T4 / T5 cells of the "
               "census; gray: every fiber of the section). Each section is turned so that its strongest set of parallel lines is horizontal. In the fly "
               "the fibers of one row of columns travel together as a sheet, and the sheets are about 10 um apart. Aedes fibers travel in bands too, "
               "but the bands are wider apart and each holds more rows.</p>" + img(pc)]
        pb = os.path.join(da, "chiasm_wide_bands.png")
        if os.path.exists(pb):
            top.append("<h2>2. Aedes: each band of fibers comes from one stripe of the map</h2><p>Left: one 60 um cross-section of the fibers; the dense "
                       "bands are colored. Right: where the dendrites of the same cells sit on the medulla (T4) or lobula (T5), in the same colors. "
                       "Each band is a stripe about 3 columns wide, and neighbouring bands are neighbouring stripes.</p>" + img(pb))
        parts = top + [p_.replace("<h2>Fly:", "<h2>3. Fly, plane by plane:") for p_ in parts]
        html = ("<!doctype html><meta charset='utf-8'><title>Second optic chiasm: fly against Aedes</title>"
                "<body style='font-family:Helvetica,Arial,sans-serif;max-width:1700px;margin:24px auto;line-height:1.45'>"
                "<h1>Second optic chiasm: rows in the fly, wider bands in Aedes</h1>"
                "<p>Fibers leaving the medulla, cut across. In the fly (skeletons of cells with published columns) every row of "
                "columns leaves as its own sheet. In Aedes (segmentation cross-sections) the T4 and T5 fibers run in bands of about "
                "three rows each. This corrects the earlier 24 um Aedes patches, which sat inside one band and so looked like a "
                "continuous field.</p>" + "".join(parts) + "</body>")
        hp = os.path.join(da, "chiasm_fly.html")
        open(hp, "w").write(html)
        print(f"written {hp}")


if __name__ == "__main__":
    a_ = sys.argv[1:]
    if a_ == ["fetch_t4"]:
        fetch_t4()
    elif a_ and a_[0] == "run":
        main(a_[1] if len(a_) > 1 else None)
    else:
        sys.exit(__doc__)
