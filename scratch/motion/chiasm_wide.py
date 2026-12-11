"""A WIDE cross-section of the Aedes second chiasm at the spots of chiasm_patch.py: 60 x 60 um instead of 24.
Why: in the fly the fibers of one row of columns travel as a sheet and the sheets are ~10 um apart (chiasm_fly.py:
~1.3 column spacings, stacked along the map direction that is KEPT). A 24 um patch holds only 2-4 such sheets, and
chiasm_patch.py looked for a comb along the SQUEEZED direction and for lines up to 5 um apart only. The 24 um
patches show bands of T4 / T5 fibers with gaps ~14 um apart, which a patch that small cannot settle.
fetch    one oblique slab (trunks.read_slab, 1 um thick, across the fibers' mean direction) per type, from cloud
         storage; supervoxels named with read-only get_roots at the dendrite table's time (as chiasm_patch.py; the
         patch's own names are reused), 50,000 per call, CAVE_GAP s apart, on an error wait 180 s, one retry, stop.
analyze  profiles; the census T4 / T5 fibers (one per cell); the family-free line test over 3-20 um (slow on all
         profiles).
bands    the dense bands of the section, and where the dendrites of each band's census fibers sit on the map.
RESULTS 2026-12-10 (one 60 um section each; 4 + 4 get_roots calls, 15 s apart, all answered): 11,597 / 10,783
axon-sized crossing profiles (T4 / T5 section), 608 / 583 census fibers. The fibers run in separate dense BANDS
(8 per um2 against a median 4): 6 (T4) and 5 (T5) bands, 1.5-3.5 um thick (one 6.7), 6-23 um long, holding 58% / 42%
of the census fibers on ~10% of the section. Line test on the census fibers: 17.5 um apart, strength 99 (jittered:
95% below 24) for T4; 10.3 um, 30 (11) for T5. Each band's dendrites form ONE STRIPE of the map: 2.6-4.4 columns
thin (sd 4.2-7.1 um against 15-17 um for a random draw, p 0.00 for all 11 bands) and 4-9 columns long (limited by the
section); neighbouring bands are neighbouring stripes, centres ~13-14 um = ~2.5 columns apart; all lobula-plate
layers mixed in a band (top layer 30-43%). So a band = ~2.5-3 rows of columns (the fly: one zigzag row per sheet,
10 um apart). Both numbers are upper bounds: the dendrite positions scatter ~4 um (thickness), and a faint band
between two found ones would be missed (spacing).
Writes figures/motion/<run>/chiasm_wide_<T>.pkl, chiasm_wide_<T>.tsv (census fibers), chiasm_wide_<T>_all.tsv,
chiasm_wide_summary.tsv, chiasm_wide_bands.tsv, chiasm_wide_<T>_fibers.tsv, chiasm_wide_bands.png.
Usage: chiasm_wide.py fetch RUN T4|T5 | analyze RUN | bands RUN"""
import glob
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trunks as TK  # noqa: E402
from common import run_dir  # noqa: E402
from chiasm_patch import AXON, COLS, ROOT_TIME  # noqa: E402
from faab.config import fig  # noqa: E402

WIDE = 60.0


def fetch(run, typ):
    import caveclient
    from cloudvolume import CloudVolume
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    small = pickle.load(open(os.path.join(d, f"chiasm_patch_{typ}.pkl"), "rb"))
    p = os.path.join(d, f"chiasm_wide_{typ}.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    c, tm = np.asarray(small["centre"], float), np.asarray(small["direction"], float)
    e1 = np.cross(tm, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(tm, e1)
    cache.update(centre=c, a=tm, e1=e1, e2=e2)
    client = caveclient.CAVEclient(DATASTACK)
    vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                      fill_missing=True, bounded=False, mip=1)
    res = np.array(vol.resolution, float)
    off, cs = np.array(vol.meta.voxel_offset(1), int), np.array(vol.meta.chunk_size(1), int)
    if "slab" not in cache:
        TK.SIZE = WIDE
        t0 = time.time()
        print(f"{typ}: {WIDE:.0f} x {WIDE:.0f} x {TK.THICK:.0f} um slab at um {c.round(1)}, across the fibers {tm.round(2)}", flush=True)
        sl = TK.slim(TK.read_slab(vol, res, off, cs, c, tm, e1, e2, 0.0))
        cache["slab"] = sl
        print(f"  {sl['chunks']} chunks, {len(sl['sv']):,} supervoxels of >= {TK.MIN_SV} voxels, background {sl['background']:.1%} ({time.time() - t0:.0f} s)", flush=True)
        pickle.dump(cache, open(p, "wb"))
    sv2root = cache.setdefault("sv2root", {})
    for k, v in small.get("sv2root", {}).items():
        sv2root.setdefault(int(k), int(v))
    need = sorted({int(v) for v in cache["slab"]["sv"] if int(v) not in sv2root})
    print(f"  supervoxels to name: {len(need):,} ({-(-len(need) // 50000)} CAVE calls, {TK.CAVE_GAP:.0f} s apart)", flush=True)
    t = time.time() - 60
    for i in range(0, len(need), 50000):
        chunk = np.array(need[i:i + 50000], dtype=np.int64)
        for attempt in (1, 2):
            t = throttle(t, TK.CAVE_GAP)
            try:
                roots = np.asarray(client.chunkedgraph.get_roots(chunk, timestamp=ROOT_TIME)).astype(np.int64)
                break
            except Exception as e:
                print(f"  get_roots attempt {attempt} failed: {str(e)[:100]}", flush=True)
                if attempt == 2:
                    pickle.dump(cache, open(p, "wb"))
                    sys.exit("CAVE did not answer twice: stopped (the cutout is cached; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
        pickle.dump(cache, open(p, "wb"))
        print(f"    named {min(i + 50000, len(need)):,} / {len(need):,}", flush=True)
    print(f"  cached {p}")


def sections(run):
    """{type: (census fibers DataFrame root, p1, p2, area_um2; all axon-sized crossing profiles DataFrame)}"""
    d = run_dir(run)
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    known = D[D.base_x.notna()].set_index("root")
    out = {}
    for typ in ("T4", "T5"):
        p = os.path.join(d, f"chiasm_wide_{typ}.pkl")
        if not os.path.exists(p):
            continue
        c = pickle.load(open(p, "rb"))
        P = TK.profiles(dict(slabs={0.0: c["slab"]}, sv2root=c["sv2root"], centre=c["centre"], a=c["a"], e1=c["e1"], e2=c["e2"]))
        P["type"] = P.root.map(known.type).fillna("")
        Z = P[P.area_um2.between(*AXON) & (P.span >= TK.TRUNK["span"])]
        G = Z[Z.type == typ].sort_values("area_um2", ascending=False).drop_duplicates("root")
        out[typ] = (G, Z)
    return out


def analyze(run):
    d = run_dir(run)
    rows = []
    for typ, (G, Z) in sections(run).items():
        Q = G[["p1", "p2"]].to_numpy(float)
        print(f"\n{typ}: {WIDE:.0f} um section: {len(Z):,} axon-sized profiles that cross the slab; census {typ} fibers {len(G)} (one column = {COLS[typ]} um on the neuropil)")
        allp = Z[["p1", "p2"]].to_numpy(float)
        allp = allp[np.random.default_rng(0).choice(len(allp), min(3000, len(allp)), replace=False)]     # a sample: the test is slow on 11,000 points
        for lbl, pts, nn in ((f"{typ} census fibers", Q, 300), ("axon-sized profiles (a sample of 3,000)", allp, 30)):
            for lam, sg in ((np.arange(3.0, 20.01, 0.1), 4.0), (np.arange(2.0, 9.01, 0.1), 3.0)):
                per = TK.periodic(pts, lam=lam, n_null=nn, sigma=sg)
                print(f"   {lbl:<24} lines {lam[0]:.0f}-{lam[-1]:.0f} um apart: strongest {per[0]:.1f} um, stacked along {per[1]:.0f} deg, strength {per[2]:.1f} "
                      f"(jittered by {sg:.0f} um: 95% below {per[3]:.1f}; as strong in {per[4]:.1%})")
                rows.append(dict(type=typ, points=lbl, n=len(pts), lam_lo=lam[0], lam_hi=lam[-1], lines_um=per[0], deg=per[1], strength=per[2], null95=per[3], p=per[4]))
        G.assign(root=G.root.astype(str)).to_csv(os.path.join(d, f"chiasm_wide_{typ}.tsv"), sep="\t", index=False)
        Z.assign(root=Z.root.astype(str))[["root", "type", "p1", "p2", "area_um2"]].to_csv(os.path.join(d, f"chiasm_wide_{typ}_all.tsv"), sep="\t", index=False)
    pd.DataFrame(rows).to_csv(os.path.join(d, "chiasm_wide_summary.tsv"), sep="\t", index=False)


def bands(run, r_dens=1.5, r_link=1.0, min_prof=100, k_dens=1.5):
    """the BANDS of the wide sections: dense fascicles = axon-sized profiles whose local density (within r_dens um) is
    at least k_dens x the section's median, linked within r_link um, >= min_prof profiles. Per band: its size in the
    section; where the dendrites of its census fibers sit on the neuropil chart (a stripe of the map = rows of
    columns? thickness of the dendrite set along its thin direction, against as many census fibers of the section
    drawn at random), and which lobula-plate layers they go to. No network.
    Writes chiasm_wide_bands.tsv, chiasm_wide_<T>_fibers.tsv, chiasm_wide_bands.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import ct1_terminals as CT
    import features as FT
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    d = run_dir(run)
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    known = D[D.base_x.notna()].set_index("root")
    fr = FT.load_aedes(run)
    F, L, Tin = fr["faces"]["ME"], fr["lo"], fr["t45_in"]
    rng = np.random.default_rng(0)
    S = sections(run)
    okabe = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
    fig_, ax = plt.subplots(len(S), 2, figsize=(17, 8.6 * len(S)), squeeze=False)
    rows = []
    for ti, (typ, (G, Z)) in enumerate(S.items()):
        Q = Z[["p1", "p2"]].to_numpy(float)
        tr = cKDTree(Q)
        dens = np.array([len(x) for x in tr.query_ball_point(Q, r_dens)]) / (np.pi * r_dens ** 2)
        dense = dens >= k_dens * np.median(dens)
        idx = np.where(dense)[0]
        pr = cKDTree(Q[idx]).query_pairs(r_link, output_type="ndarray")
        _, comp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx))), directed=False)
        size = np.bincount(comp)
        keep = np.where(size >= min_prof)[0]
        band_of = np.full(len(Z), -1)
        for bi, c in enumerate(keep[np.argsort(-size[keep])]):
            band_of[idx[comp == c]] = bi
        nb = len(keep)
        inb = band_of >= 0
        # census fibers: the band of the nearest band profile within r_dens
        gq = G[["p1", "p2"]].to_numpy(float)
        dq, jq = cKDTree(Q[inb]).query(gq)
        gb = np.where(dq <= r_dens, band_of[inb][jq], -1)
        # dendrites on the neuropil chart
        reg = "ME" if typ == "T4" else "LO"
        b = Tin[(Tin.reg == reg) & (Tin.post_type == typ)][["x", "y", "z"]].to_numpy(float)
        b = b[rng.choice(len(b), min(60000, len(b)), replace=False)]
        proj = (lambda Q_: CT.slide(F, Q_, 0.86)) if reg == "ME" else (lambda Q_: CT.to_layer(L, Q_, -1.5))
        fb = CT.build_chart(proj(b))
        base = known.loc[G.root, ["base_x", "base_y", "base_z"]].to_numpy(float)
        _, buv, on = CT.chart(proj(base), fb)
        layer = known.loc[G.root, "layer"].to_numpy() if "layer" in known.columns else np.full(len(G), np.nan)
        Gx = G.assign(band=gb, bu=buv[:, 0], bv=buv[:, 1], on_chart=on, layer=layer, root=G.root.astype(str))
        Gx.to_csv(os.path.join(d, f"chiasm_wide_{typ}_fibers.tsv"), sep="\t", index=False)
        area_b = inb.sum() / np.median(dens[inb])
        print(f"\n{typ}: {len(Z):,} axon-sized profiles in {WIDE:.0f} x {WIDE:.0f} um; density median {np.median(dens):.1f} per um2, in the bands {np.median(dens[inb]):.1f}; "
              f"{nb} bands hold {inb.mean():.0%} of all profiles on ~{area_b / WIDE ** 2:.0%} of the section, and {np.mean(gb >= 0):.0%} of the {len(G)} census {typ} fibers")
        col = COLS[typ]

        def thin(P2):
            c_ = np.cov((P2 - P2.mean(axis=0)).T)
            ev, evec = np.linalg.eigh(c_)
            return float(np.sqrt(ev[0])), float(np.sqrt(ev[1])), evec[:, 0]

        okc = np.where(on)[0]
        for bi in range(nb):
            m = band_of == bi
            st, sl, _ = thin(Q[m])
            g = np.where((gb == bi) & on)[0]
            rec = dict(type=typ, band=bi, profiles=int(m.sum()), thick_um=2 * st, length_um=2 * 1.73 * sl, density=float(np.median(dens[m])), census=int((gb == bi).sum()))
            if len(g) >= 8:
                dt, dl, dv = thin(buv[g])
                nul = np.array([thin(buv[rng.choice(okc, len(g), replace=False)])[0] for _ in range(500)])
                lay = pd.Series(layer[g]).value_counts(normalize=True)
                rec.update(dend_thin_um=dt, dend_long_um=dl, dend_thin_cols=2 * 1.73 * dt / col, dend_long_cols=2 * 1.73 * dl / col, thin_chance_um=float(np.median(nul)),
                           thin_p=float((nul <= dt).mean()), across_deg=float(np.degrees(np.arctan2(dv[1], dv[0])) % 180), cu=float(buv[g, 0].mean()), cv=float(buv[g, 1].mean()),
                           top_layer=lay.index[0] if len(lay) else np.nan, top_layer_share=float(lay.iloc[0]) if len(lay) else np.nan)
            rows.append(rec)
        # figure
        q = ax[ti, 0]
        q.scatter(Q[~inb, 0], Q[~inb, 1], s=2, c="#c8c8c8", lw=0)
        for bi in range(nb):
            m = band_of == bi
            q.scatter(Q[m, 0], Q[m, 1], s=3, c=okabe[bi % 8], lw=0, alpha=0.45)
        q.scatter(gq[gb < 0, 0], gq[gb < 0, 1], s=16, c="#ffffff", edgecolors="#555555", linewidths=0.5)
        for bi in range(nb):
            q.scatter(gq[gb == bi, 0], gq[gb == bi, 1], s=22, c=okabe[bi % 8], edgecolors="#000000", linewidths=0.4)
        q.set_aspect("equal")
        q.set_xlabel("um")
        q.set_ylabel("um")
        q.set_title(f"{typ} fibers on the way to the lobula plate: one {WIDE:.0f} um cross-section\nsmall dots = every fiber ({len(Z):,}), colored = the dense bands; "
                    f"circles = {typ} cells with a known dendrite ({len(G)})", fontsize=11, loc="left")
        q = ax[ti, 1]
        q.scatter(buv[on & (gb < 0), 0], buv[on & (gb < 0), 1], s=16, c="#ffffff", edgecolors="#888888", linewidths=0.5, label="fiber between the bands")
        for bi in range(nb):
            g = on & (gb == bi)
            q.scatter(buv[g, 0], buv[g, 1], s=26, c=okabe[bi % 8], edgecolors="#000000", linewidths=0.4)
        q.set_aspect("equal")
        q.set_xlabel(f"um on the {'medulla' if typ == 'T4' else 'lobula'} map (one column = {col} um)")
        q.set_ylabel("um")
        q.legend(frameon=False, fontsize=9)
        q.set_title(f"Where the dendrites of those {typ} cells sit on the {'medulla' if typ == 'T4' else 'lobula'}, same colors:\none band = one stripe of the map?",
                    fontsize=11, loc="left")
        for z in ax[ti]:
            z.spines[["top", "right"]].set_visible(False)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(d, "chiasm_wide_bands.tsv"), sep="\t", index=False)
    print("\nBANDS (size in the section; the dendrites of the band's census fibers on the neuropil: thin x long extent in columns, thin sd against a random draw):")
    print("   " + R.round(2).to_string(index=False).replace("\n", "\n   "))
    plt.tight_layout()
    p = os.path.join(d, "chiasm_wide_bands.png")
    plt.savefig(p, dpi=85)
    print(f"written {p}")
    return R


if __name__ == "__main__":
    a_ = sys.argv[1:]
    if len(a_) == 2 and a_[0] == "bands":
        bands(a_[1])
    elif len(a_) == 3 and a_[0] == "fetch":
        fetch(a_[1], a_[2])
    elif len(a_) == 2 and a_[0] == "analyze":
        analyze(a_[1])
    else:
        sys.exit(__doc__)
