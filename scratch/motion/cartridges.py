"""Cartridge (column) centres over the WHOLE right medulla from lamina-axon TRUNKS at the distal face (David
2026-12-22: "Running CAVE calls is not a problem as long as we are not hitting it too hard. Go ahead."). The lamina
axons' flat-chart home positions are ~one column noisy (same-bundle axons a median 5.9 um apart), but their trunks in
thin slabs sit 0.4-0.9 um from their bundle's axis (trunks_stack.py, one 40 um patch). So: tile the medulla with the
same 40 um oblique slabs (trunks.read_slab) at distal depths, then find the bundles without labels.

tiles    tile centres: a grid on the flat chart (aedes_map: Isomap of the Mi1-like anchors) every STEP um inside the
         anchors' hull, carried to 3D by the local affine map of the K nearest anchors, slid along the local column
         axis (AxisFrame) to each depth; per tile its own axis a and in-plane e1, e2. -> cartridges_tiles.tsv
fetch    per tile x depth: read the slab from cloud storage (no CAVE), keep supervoxels of >= MIN_SV voxels; then name
         them with batched read-only get_roots at the run's checkpoint, CAVE_GAP s apart (on an error wait 180 s, one
         retry, then stop; the cache keeps what is done, a rerun goes on). -> cartridges.pkl
Then: profiles -> lamina_reach (follow: each tile's own fitted step between its two slabs; root_sites) -> bundles ->
cartridges (merge_bundles: by SIDEWAYS distance; split list; wiring). restack TILE puts a tile's second slab under
its first when the two do not overlap (then fetch again).
Usage: cartridges.py tiles | restack RUN TILE | fetch | profiles | lamina_reach | bundles | cartridges | link |
       fly_fetch | fly | fly_degraded"""
import json
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
import trunks as TR  # noqa: E402

DEPTHS = (0.10, 0.16)      # distal: lamina axons in tight bundles (trunks_stack: L1 / L2 end ~0.22); two to follow a fiber
STEP = 34.0                # um between tile centres on the flat chart (tiles are 40 um: a little overlap)
K = 12                     # anchors for the local uv -> 3D map
CAVE_GAP = TR.CAVE_GAP     # 15 s between get_roots calls


def tiles(run="20261206"):
    import features as FT
    d = run_dir(run)
    A = pd.read_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t")
    UV, P = A[["u", "v"]].to_numpy(float), A[["x", "y", "z"]].to_numpy(float)
    hull = Delaunay(UV)
    tree = cKDTree(UV)
    u0, v0 = UV.min(0)
    u1, v1 = UV.max(0)
    F = FT.load_aedes(run)["faces"]["ME"]
    rows = []
    for u in np.arange(u0 + STEP / 2, u1, STEP):
        for v in np.arange(v0 + STEP / 2, v1, STEP):
            q = np.array([u, v])
            # keep a tile if its centre is in the hull or within half a tile of an anchor
            if hull.find_simplex(q) < 0 and tree.query(q)[0] > STEP / 2:
                continue
            _, j = tree.query(q, k=K)
            Xa = np.c_[UV[j] - q, np.ones(len(j))]
            M, *_ = np.linalg.lstsq(Xa, P[j], rcond=None)
            c3 = M[-1]                                   # the local affine map at q
            for dep in DEPTHS:
                c = F.slide(c3[None], dep)[0]
                a = F.normal(c[None])[0]
                e1 = np.cross(a, [0, 0, 1.0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(a, e1)
                rows.append(dict(tile=f"{u:.0f}_{v:.0f}", u=u, v=v, depth=dep, cx=c[0], cy=c[1], cz=c[2],
                                 ax=a[0], ay=a[1], az=a[2], e1x=e1[0], e1y=e1[1], e1z=e1[2], e2x=e2[0], e2y=e2[1],
                                 e2z=e2[2]))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t", index=False)
    print(f"{T.tile.nunique()} tiles x {len(DEPTHS)} depths = {len(T)} slabs of {TR.SIZE:.0f} x {TR.SIZE:.0f} x "
          f"{TR.THICK:.0f} um (grid every {STEP:.0f} um on the flat chart) -> cartridges_tiles.tsv")
    return T


def restack(run="20261206", tile=None, step=5.0):
    """Put a tile's second slab directly under its first: centre = first centre + `step` um along the first slab's
    axis, same frame. For a tile whose two slabs do not overlap (2026-12-23: tile 31_-6, the slab 'at depth 0.16' lay
    24 um to the side of the one at 0.10, so only half the tile could be followed). Rewrites the row in
    cartridges_tiles.tsv and drops the slab from the cache; `fetch` then reads it again."""
    d = run_dir(run)
    p = os.path.join(d, "cartridges_tiles.tsv")
    T = pd.read_csv(p, sep="\t")
    i0 = T.index[(T.tile == tile) & (T.depth == DEPTHS[0])][0]
    i1 = T.index[(T.tile == tile) & (T.depth == DEPTHS[1])][0]
    old = T.loc[i1, ["cx", "cy", "cz"]].to_numpy(float)
    c = T.loc[i0, ["cx", "cy", "cz"]].to_numpy(float) + float(step) * T.loc[i0, ["ax", "ay", "az"]].to_numpy(float)
    T.loc[i1, ["cx", "cy", "cz"]] = c
    for k in ["ax", "ay", "az", "e1x", "e1y", "e1z", "e2x", "e2y", "e2z"]:
        T.loc[i1, k] = T.loc[i0, k]
    T.to_csv(p, sep="\t", index=False)
    pk = os.path.join(d, "cartridges.pkl")
    cache = pickle.load(open(pk, "rb"))
    had = cache["slabs"].pop((tile, float(DEPTHS[1])), None) is not None
    pickle.dump(cache, open(pk, "wb"))
    print(f"tile {tile}: second slab moved {np.linalg.norm(c - old):.1f} um to {step} um under the first; cached slab "
          f"{'dropped' if had else 'was not cached'}; now run fetch")


def fetch(run="20261206"):
    import caveclient
    from cloudvolume import CloudVolume
    from faab import synsnap
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    T = pd.read_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t")
    p = os.path.join(d, "cartridges.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {"slabs": {}, "sv2root": {}}
    tag = json.load(open(os.path.join(d, "meta.json")))["tag"]
    when = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None).tags().set_index("tag").loc[tag].timestamp.to_pydatetime()
    cache["tag"], cache["when"] = tag, when
    client = caveclient.CAVEclient(DATASTACK)
    vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                      fill_missing=True, bounded=False, mip=1)
    res = np.array(vol.resolution, float)
    off, cs = np.array(vol.meta.voxel_offset(1), int), np.array(vol.meta.chunk_size(1), int)
    print(f"{len(T)} slabs; roots asked at checkpoint {tag} ({when:%Y-%m-%d %H:%M} UTC); {len(cache['slabs'])} cached",
          flush=True)
    t_all = time.time()
    for i, r in T.reset_index(drop=True).iterrows():
        key = (r.tile, float(r.depth))
        if key in cache["slabs"]:
            continue
        c = np.array([r.cx, r.cy, r.cz])
        a, e1, e2 = np.array([r.ax, r.ay, r.az]), np.array([r.e1x, r.e1y, r.e1z]), np.array([r.e2x, r.e2y, r.e2z])
        t0 = time.time()
        sl = TR.slim(TR.read_slab(vol, res, off, cs, c, a, e1, e2, 0.0))
        sl.update(centre=c, a=a, e1=e1, e2=e2, tile=r.tile, depth=float(r.depth))
        cache["slabs"][key] = sl
        print(f"  slab {i + 1} / {len(T)} tile {r.tile} depth {r.depth:.2f}: {sl['chunks']} chunks, {len(sl['sv']):,} "
              f"named-size supervoxels, background {sl['background']:.0%} ({time.time() - t0:.0f} s; "
              f"{(time.time() - t_all) / 60:.0f} min in all)", flush=True)
        if (i + 1) % 5 == 0:
            pickle.dump(cache, open(p, "wb"))
    pickle.dump(cache, open(p, "wb"))
    sv2root = cache["sv2root"]
    need = sorted({int(v) for sl in cache["slabs"].values() for v in sl["sv"] if int(v) not in sv2root})
    print(f"supervoxels to name: {len(need):,} ({-(-len(need) // 50000)} get_roots calls, {CAVE_GAP:.0f} s apart)",
          flush=True)
    t = time.time() - CAVE_GAP
    for i in range(0, len(need), 50000):
        chunk = np.array(need[i:i + 50000], dtype=np.int64)
        for attempt in (1, 2):
            t = throttle(t, CAVE_GAP)
            try:
                roots = np.asarray(client.chunkedgraph.get_roots(chunk, timestamp=when)).astype(np.int64)
                break
            except Exception as e:
                print(f"  get_roots attempt {attempt} failed: {str(e)[:100]}", flush=True)
                if attempt == 2:
                    pickle.dump(cache, open(p, "wb"))
                    sys.exit("CAVE did not answer twice: stopped (slabs and names so far are cached; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
        if (i // 50000) % 5 == 4:
            pickle.dump(cache, open(p, "wb"))
        print(f"  named {min(i + 50000, len(need)):,} / {len(need):,}", flush=True)
    pickle.dump(cache, open(p, "wb"))
    print(f"cached {p} ({(time.time() - t_all) / 60:.0f} min)")


def profiles(run="20261206"):
    """trunks.profiles per slab, each slab in its own frame (centre, a, e1, e2; s = 0). Adds tile, the root's run
    label (cells.tsv) and shape group (clusters.tsv), and x, y, z in um. -> cartridges_profiles.parquet"""
    d = run_dir(run)
    cache = pickle.load(open(os.path.join(d, "cartridges.pkl"), "rb"))
    out = []
    for key, sl in cache["slabs"].items():
        one = {"centre": sl["centre"], "a": sl["a"], "e1": sl["e1"], "e2": sl["e2"], "sv2root": cache["sv2root"],
               "slabs": {sl["depth"]: dict(sl, s=0.0)}}
        P = TR.profiles(one).assign(tile=sl["tile"])
        out.append(P)
    P = pd.concat(out, ignore_index=True)
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    P["root"] = P.root.astype(np.int64)
    lab = C.set_index("id").label
    grp = K.set_index("cell").cluster.replace({"c01": "Mi1-like", "c09": "Mi1-like"})
    rs = P.root.astype(str)
    P["label"] = rs.map(lab).fillna("")
    P["group"] = rs.map(grp).fillna("")
    P.to_parquet(os.path.join(d, "cartridges_profiles.parquet"), index=False)
    t = P[(P.span >= TR.TRUNK["span"]) & (P.area_um2 >= TR.TRUNK["area"])]
    print(f"{len(P):,} profiles of {P.root.nunique():,} roots in {len(cache['slabs'])} slabs; trunk-like {len(t):,}")
    for dep, g in t.groupby("depth"):
        print(f"  depth {dep:.2f}: trunk-like {len(g):,} ({g.root.nunique():,} roots); labeled lamina "
              f"{g.label.isin(['L1', 'L2', 'L3', 'L4', 'L5', 'R7', 'R8']).sum():,}; shape groups {(g.group != '').sum():,}")


LAM = ["L1", "L2", "L3", "L4", "L5", "R7", "R8"]
THROUGH = 1.5   # um sideways between the two depths (perpendicular to the tile's column axis) for a through fiber


def through_fibers(P, T):
    """trunk-like profiles of roots that cross BOTH depths of a tile as trunks within THROUGH um sideways; the profile
    at depth 0.10 is kept (with the sideways step). P: profiles; T: tiles table (for the column axis)"""
    t = P[(P.span >= TR.TRUNK["span"]) & (P.area_um2 >= TR.TRUNK["area"])]
    a = t[t.depth == DEPTHS[0]]
    b = t[t.depth == DEPTHS[1]][["tile", "root", "x", "y", "z", "area_um2"]]
    m = a.merge(b, on=["tile", "root"], suffixes=("", "_b"))
    ax = T[T.depth == DEPTHS[0]].set_index("tile")[["ax", "ay", "az"]]
    A = ax.loc[m.tile].to_numpy(float)
    dv = m[["x_b", "y_b", "z_b"]].to_numpy(float) - m[["x", "y", "z"]].to_numpy(float)
    lat = dv - (dv * A).sum(1)[:, None] * A
    m["side_step"] = np.linalg.norm(lat, axis=1)
    m["area2"] = 0.5 * (m.area_um2 + m.area_um2_b)
    m = m.sort_values("side_step").drop_duplicates(["tile", "root"])
    return m[m.side_step <= THROUGH]


def follow(P, T):
    """Every root with a trunk-like profile at EITHER depth of a tile, one row per (tile, root), placed in the tile's
    depth-0.10 slab (2026-12-23). The tile axis is not used: the fibers run 10-35 degrees off it, and where the two
    slabs were not stacked along the fibers the old rule (sideways step from the axis <= 3 um) lost most fibers = the
    'hole' in the middle of the map. Instead each tile gets its OWN step: a robust affine map from the slab position to
    the 3D displacement between a root's profiles at the two depths, fitted on the roots with one profile at each.
      seen 'both'  the pair of profiles that fits the step best; position = its depth-0.10 profile; side_step = the
                   misfit (um)
      seen '0.10'  only there (mostly at a tile edge, the fiber leaves the second slab): its largest profile
      seen '0.16'  only there: its largest profile moved back by the fitted step (about 1 um less exact)"""
    t = P[(P.span >= TR.TRUNK["span"]) & (P.area_um2 >= TR.TRUNK["area"])]
    X, Xb = ["x", "y", "z"], ["x_b", "y_b", "z_b"]
    keep = ["tile", "root", "label", "group", "seen", "side_step", "area2", "p1", "p2", "x", "y", "z", "dx", "dy", "dz"]
    nan3 = dict(dx=np.nan, dy=np.nan, dz=np.nan)
    out = []
    for tile, g in t.groupby("tile"):
        r0 = T[(T.tile == tile) & (T.depth == DEPTHS[0])].iloc[0]
        c0 = r0[["cx", "cy", "cz"]].to_numpy(float)
        e1, e2 = r0[["e1x", "e1y", "e1z"]].to_numpy(float), r0[["e2x", "e2y", "e2z"]].to_numpy(float)
        a, b = g[g.depth == DEPTHS[0]], g[g.depth == DEPTHS[1]]
        m = a.merge(b[["root", "x", "y", "z", "p1", "p2", "area_um2"]], on="root", suffixes=("", "_b"))
        Cb = None
        if len(m):
            dv = m[Xb].to_numpy(float) - m[X].to_numpy(float)
            Q = np.c_[np.ones(len(m)), m.p1.to_numpy(float), m.p2.to_numpy(float)]
            Qb = np.c_[np.ones(len(m)), m.p1_b.to_numpy(float), m.p2_b.to_numpy(float)]
            one = (m.groupby("root").root.transform("size") == 1).to_numpy()
            C = np.zeros((3, 3))
            C[0] = np.median(dv[one] if one.any() else dv, axis=0)
            for thr in (6.0, 4.0, 3.0, 2.0, 1.5, 1.5):
                w = one & (np.linalg.norm(dv - Q @ C, axis=1) <= thr)
                if w.sum() < 20:
                    break
                C, *_ = np.linalg.lstsq(Q[w], dv[w], rcond=None)
                Cb, *_ = np.linalg.lstsq(Qb[w], dv[w], rcond=None)
            m = m.assign(side_step=np.linalg.norm(dv - Q @ C, axis=1), area2=0.5 * (m.area_um2 + m.area_um2_b),
                         seen="both", dx=dv[:, 0], dy=dv[:, 1], dz=dv[:, 2])
            out.append(m.sort_values("side_step").drop_duplicates("root")[keep])
        big = lambda s: s.sort_values("area_um2", ascending=False).drop_duplicates("root")  # noqa: E731
        ao = big(a[~a.root.isin(b.root)])
        out.append(ao.assign(side_step=np.nan, area2=ao.area_um2, seen=f"{DEPTHS[0]:.2f}", **nan3)[keep])
        bo = big(b[~b.root.isin(a.root)])
        if Cb is not None and len(bo):
            Xp = bo[X].to_numpy(float) - np.c_[np.ones(len(bo)), bo.p1.to_numpy(float), bo.p2.to_numpy(float)] @ Cb
            bo = bo.assign(x=Xp[:, 0], y=Xp[:, 1], z=Xp[:, 2], p1=(Xp - c0) @ e1, p2=(Xp - c0) @ e2, side_step=np.nan,
                           area2=bo.area_um2, seen=f"{DEPTHS[1]:.2f}", **nan3)
            bo = bo[(bo.p1.abs() <= TR.SIZE / 2 + 3) & (bo.p2.abs() <= TR.SIZE / 2 + 3)]
            out.append(bo[keep])
    return pd.concat(out, ignore_index=True)


SITES = ["out_LA", "in_LA", "out_ME", "in_ME", "out_all", "in_all"]


def root_sites(d, roots, tag):
    """per root: output and input sites in LA_R, in ME_R and in all, from the local synapse snapshot at the run's
    checkpoint (no CAVE) and faab.ol_meshes. Kept in cartridges_root_sites.parquet, only new roots are counted."""
    from faab import ol_meshes, synsnap
    from common import VOX
    p = os.path.join(d, "cartridges_root_sites.parquet")
    have = pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame(columns=["root"] + SITES)
    need = sorted(set(int(r) for r in roots) - set(have.root.astype(np.int64)))
    print(f"roots: {len(set(roots)):,}; site counts kept {len(have):,}; to count {len(need):,}", flush=True)
    if need:
        S = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
        when = S.tags().set_index("tag").loc[tag].timestamp
        N = pd.DataFrame(0, index=pd.Index(need, name="root"), columns=SITES)
        for i in range(0, len(need), 2000):
            part = need[i:i + 2000]
            for side, word in (("pre", "out"), ("post", "in")):
                df = S.synapses(**{side: part}, when=when, positions=True)
                reg = np.asarray(ol_meshes.assign(df[[f"{side}_x", f"{side}_y", f"{side}_z"]].to_numpy(float) * VOX))
                r = df[f"{side}_root"].to_numpy(np.int64)
                for col, mask in ((f"{word}_LA", reg == "LA_R"), (f"{word}_ME", reg == "ME_R"), (f"{word}_all", None)):
                    c = pd.Series(r if mask is None else r[mask]).value_counts()
                    N.loc[c.index, col] = c.to_numpy()
            print(f"  {min(i + 2000, len(need)):,} / {len(need):,} roots", flush=True)
            if (i // 2000) % 5 == 4:
                pd.concat([have, N.iloc[:i + 2000].reset_index()], ignore_index=True).to_parquet(p, index=False)
        have = pd.concat([have, N.reset_index()], ignore_index=True)
        have.to_parquet(p, index=False)
    return have.assign(root=have.root.astype(np.int64)).set_index("root")[SITES].astype(int)


def accept(Q, cut, min_n=3, d_min=0.0):
    """bundle labels for the fiber positions Q [n, 2]: average-linkage clusters cut at `cut`; clusters of >= 3 fibers
    are bundles; with min_n 2 or 1 the smaller clusters are taken too, pairs before singles, but only when their centre
    is >= d_min from every bundle already taken (so a stray fiber of a found column does not become a second column).
    Returns labels, 0 = not in a bundle. (2026-12-23, to raise coverage: with >= 3 required, a column with 4-7 fibers
    is lost as soon as a few are missing - the fly with 60% of its fibers kept finds 19% of its columns.)"""
    from scipy.cluster.hierarchy import fcluster, linkage
    Q = np.asarray(Q, float)
    if len(Q) == 0:
        return np.zeros(0, int)
    lab = fcluster(linkage(Q, "average"), cut, "distance") if len(Q) > 1 else np.array([1])
    size = np.bincount(lab)
    cen = {b: Q[lab == b].mean(0) for b in np.unique(lab)}
    ok = [b for b in cen if size[b] >= 3]
    for k in (2, 1):
        if min_n > k:
            break
        for b in sorted((b for b in cen if size[b] == k), key=lambda b: tuple(cen[b])):
            if not ok or np.min(np.linalg.norm(np.array([cen[x] for x in ok]) - cen[b], axis=1)) >= d_min:
                ok.append(b)
    return np.where(np.isin(lab, ok), lab, 0)


def bundles(run="20261206", select="reach", area=None, min_n=1, spacing=6.0):
    """LABEL-FREE fascicles of the distal medulla. Uses all segments. select='reach' (default since 2026-12-22): fibers
    that run through both depths (sideways step <= 3 um) and REACH THE LAMINA (>= 5 synaptic sites in LA_R;
    cartridges_fibers.parquet from lamina_reach: 99% of labeled lamina axons, 2% of medulla-group trunks).
    select='thick' (first try, FAILED: medulla trunks are as thick and as dense, no fascicle scale): fibers with mean
    cross-section >= `area` um2 that run through both depths (<= THROUGH um sideways). Per tile at depth 0.10: average-linkage
    clusters of their positions, cut at the dip of the pair distances (pooled over tiles); a bundle = >= 3 fibers.
    Labels are used ONLY to check: the share of labeled lamina axons (L1-L5, R7, R8) that land in a bundle, the share
    of medulla-group trunks (run shape clusters) that do, the lamina types per bundle, and - in tiles with many
    labeled lamina axons - whether each labeled-only bundle has a label-free bundle within 1.5 um.
    Writes cartridges_bundles.tsv (bundle centres, x y z um), cartridges_members.tsv"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.ndimage import gaussian_filter1d
    d = run_dir(run)
    P = pd.read_parquet(os.path.join(d, "cartridges_profiles.parquet"))
    T = pd.read_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t")
    if select == "reach":
        F = pd.read_parquet(os.path.join(d, "cartridges_fibers.parquet"))
        # Only fibers seen at BOTH depths that fit the tile's own step. The ones seen at one depth (mostly at slab
        # edges) or with a larger misfit are NOT on the bundles: 12-16% lie within 1.5 um of a bundle centre, as many
        # as uniform random points (15%), typed lamina axons included (2026-12-23, tmp/cartridge_extra_fibers.py);
        # with them in, the pair distances lose their dip and neighbouring columns merge.
        F = F[(F.seen == "both") & (F.side_step <= 3.0)].copy()
    else:
        F = through_fibers(P, T)
        F["kind"] = np.where(F.label.isin(LAM), "lamina", np.where(F.group != "", "medulla group", "unlabeled"))
    print(f"through fibers (trunk at both depths): {len(F):,}; by kind {F.kind.value_counts().to_dict()}")
    print("   mean cross-section (um2) by kind, quartiles: " + "; ".join(
        f"{k} {g.area2.quantile(.25):.2f} / {g.area2.median():.2f} / {g.area2.quantile(.75):.2f}" for k, g in F.groupby("kind")))
    for thr in (0.15, 0.2, 0.25, 0.3):
        print(f"   area >= {thr}: lamina kept {(F[F.kind == 'lamina'].area2 >= thr).mean():.2f}, medulla groups kept "
              f"{(F[F.kind == 'medulla group'].area2 >= thr).mean():.2f}, unlabeled kept "
              f"{(F[F.kind == 'unlabeled'].area2 >= thr).mean():.2f}")
    if select == "reach":
        area = 0.0
        # feed-forward fibers only (lamina_dir; David 2026-12-23 took the centrifugal 'non-LMC' cells out of the link)
        G = F[(F.n_LA >= 5) & ((F.flow == "feedforward") if "flow" in F else True)].copy()
        print(f"   reaching the lamina, feed-forward: {len(G):,} ({G.kind.value_counts().to_dict()})")
    else:
        area = float(area or 0.2)
        G = F[F.area2 >= area].copy()
    # pair distances within tiles -> the cut
    dd = []
    for _, g in G.groupby("tile"):
        Q = g[["p1", "p2"]].to_numpy(float)
        if len(Q) > 1:
            pr = cKDTree(Q).query_pairs(12.0, output_type="ndarray")
            dd.append(np.linalg.norm(Q[pr[:, 0]] - Q[pr[:, 1]], axis=1))
    dd = np.concatenate(dd)
    h, ed = np.histogram(dd, bins=np.arange(0, 12.01, 0.25))
    ctr = 0.5 * (ed[1:] + ed[:-1])
    hs = gaussian_filter1d(h / np.maximum(ctr, 0.1), 1.5)
    w = (ctr > 1.0) & (ctr < 5.0)
    cut = float(ctr[w][np.argmin(hs[w])])
    print(f"thick through fibers (>= {area} um2): {len(G):,} ({G.kind.value_counts().to_dict()})")
    print("   pair density per ring area by distance (relative): " + " ".join(f"{c:.1f}:{v / hs.max():.2f}"
                                                                          for c, v in zip(ctr[1::2], hs[1::2])))
    print(f"   cut at the dip: {cut:.2f} um")
    rows, mem = [], []
    for tile, g in G.groupby("tile"):
        g = g.reset_index(drop=True)
        g["b"] = accept(g[["p1", "p2"]].to_numpy(float), cut, int(min_n), 0.7 * float(spacing))
        for b, s in g.groupby("b"):
            if b == 0:
                continue
            bid = f"{tile}:{b}"
            rows.append(dict(bundle=bid, tile=tile, n=len(s), p1=s.p1.mean(), p2=s.p2.mean(), x=s.x.mean(), y=s.y.mean(),
                             z=s.z.mean(), radius=float(np.hypot(s.p1 - s.p1.mean(), s.p2 - s.p2.mean()).median()),
                             lamina=int((s.kind == "lamina").sum()), medulla=int((s.kind == "medulla group").sum()),
                             types=",".join(sorted(s.label[s.kind == "lamina"]))))
            mem.append(s.assign(bundle=bid)[["bundle", "tile", "root", "kind", "label", "group", "p1", "p2", "area2"]])
    B = pd.DataFrame(rows)
    M = pd.concat(mem)
    inb = set(zip(M.tile, M.root))
    F["in_bundle"] = [(t, r) in inb for t, r in zip(F.tile, F.root)]
    print(f"label-free bundles (>= {int(min_n)} fibers; by size {B.n.clip(upper=3).value_counts().sort_index().to_dict()}): "
          f"{len(B):,} in {B.tile.nunique()} tiles; fibers per bundle "
          f"median {B.n.median():.0f}; a fiber {B.radius.median():.2f} um from its bundle's centre (median)")
    print("CHECKS with labels (not used to find the bundles):")
    for k, g in F.groupby("kind"):
        print(f"   {k:14s}: in a bundle {g.in_bundle.mean():.2f} of {len(g):,} (thick ones only: "
              f"{g[g.area2 >= area].in_bundle.mean():.2f})")
    tb = B[B.lamina >= 1].types.str.split(",")
    dup = tb.map(lambda L: max(pd.Series(L).value_counts()) if L else 0)
    print(f"   bundles with labeled lamina axons: {len(tb)}; with a repeated type (two L2 etc.): {(dup >= 2).sum()}")
    # spacing: nearest bundle centre within the tile, bundles away from the tile edge
    sp = []
    for _, g in B.groupby("tile"):
        Q = g[["p1", "p2"]].to_numpy(float)
        inner = (np.abs(Q) < TR.SIZE / 2 - 4).all(1)
        if len(Q) > 2 and inner.any():
            sp += list(cKDTree(Q).query(Q[inner], k=2)[0][:, 1])
    sp = np.array(sp)
    print(f"   nearest bundle centre (inner bundles): median {np.median(sp):.2f} um, 10-90% {np.percentile(sp, 10):.1f}-"
          f"{np.percentile(sp, 90):.1f} (labeled bundles in the 12-10 patch: 6.2 um apart)")
    # labeled-only bundles in well-labeled tiles
    L = F[(F.kind == "lamina")]
    hit, tot = 0, 0
    for tile, g in L.groupby("tile"):
        if len(g) < 25:
            continue
        lab = fcluster(linkage(g[["p1", "p2"]].to_numpy(float), "average"), cut, "distance") if len(g) > 1 else [1]
        g = g.assign(b=lab)
        C = g.groupby("b").filter(lambda s: len(s) >= 2).groupby("b")[["p1", "p2"]].mean().to_numpy()
        Bt = B[B.tile == tile][["p1", "p2"]].to_numpy()
        if len(C) and len(Bt):
            dmin = cKDTree(Bt).query(C)[0]
            hit += int((dmin <= 1.5).sum())
            tot += len(C)
    print(f"   labeled-only bundles (>= 2 labeled axons) in tiles with >= 25 labeled axons: {tot}; with a label-free "
          f"bundle within 1.5 um: {hit} ({hit / max(tot, 1):.2f})")
    if select == "reach" and "flow" in F:
        # the centrifugal fibers (medulla -> lamina) against the feed-forward bundles: do they travel with them, one each?
        Cf = F[(F.n_LA >= 5) & (F.flow == "centrifugal")]
        dist, per = [], []
        rng = np.random.default_rng(0)
        nul = []
        for tile, g in Cf.groupby("tile"):
            Bt = B[B.tile == tile][["p1", "p2"]].to_numpy()
            if len(Bt) < 3:
                continue
            Q = g[["p1", "p2"]].to_numpy(float)
            dd_, j = cKDTree(Bt).query(Q)
            dist += list(dd_)
            per += list(np.bincount(j[dd_ <= 1.5], minlength=len(Bt)))
            U = rng.uniform(-TR.SIZE / 2, TR.SIZE / 2, (len(Q) * 20, 2))
            nul += list(cKDTree(Bt).query(U)[0])
        dist, per = np.array(dist), np.array(per)
        print(f"   centrifugal fibers ({len(Cf):,}): distance to the nearest feed-forward bundle centre median "
              f"{np.median(dist):.2f} um (uniform random points {np.median(nul):.2f}); within 1.5 um {(dist <= 1.5).mean():.2f} "
              f"(random {(np.array(nul) <= 1.5).mean():.2f}); per bundle within 1.5 um: " + ", ".join(
                  f"{k}: {int((per == k).sum())}" for k in range(0, 4)) + f", 4+: {int((per >= 4).sum())}")
    B.to_csv(os.path.join(d, "cartridges_bundles.tsv"), sep="\t", index=False)
    M.to_csv(os.path.join(d, "cartridges_members.tsv"), sep="\t", index=False)


def lamina_reach(run="20261206"):
    """The fiber table. Every root with a trunk-like profile at either depth of a tile (`follow`), with its synaptic
    sites by neuropil (`root_sites`: local snapshot at the run's checkpoint, the roots were named there; no CAVE).
    A fiber that REACHES THE LAMINA (n_LA >= 5 sites in LA_R) is a lamina-cartridge fiber (L1-L5, R7 / R8 and, as in
    the fly, C2 / C3 / T1 / Lawf): the label-free stand-in for 'lamina axon'. Its direction (David 2026-12-23 hid
    three 'likely non-LMC cells' in the bundle link: two had ~80% of their OUTPUTS in the lamina = centrifugal, medulla
    -> lamina, like the fly's C2 / C3 / Lawf; one was a small fragment) is `flow`:
      'feedforward'  lamina -> medulla (an LMC or a photoreceptor): outputs in LA_R < 50% of its outputs
      'centrifugal'  medulla -> lamina: >= 50% of its outputs in LA_R
      'fragment'     fewer than 20 outputs in all (direction not readable)
    -> cartridges_fibers.parquet (tile, root, kind, label, group, seen, side_step, area2, p1, p2, x, y, z, n_LA, n_ME,
    n_all, out_*, in_*, flow)"""
    d = run_dir(run)
    P = pd.read_parquet(os.path.join(d, "cartridges_profiles.parquet"))
    T = pd.read_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t")
    F = follow(P, T)
    F["kind"] = np.where(F.label.isin(LAM), "lamina", np.where(F.group != "", "medulla group", "unlabeled"))
    tag = json.load(open(os.path.join(d, "meta.json")))["tag"]
    N = root_sites(d, F.root.astype(np.int64).unique(), tag)
    for c in SITES:
        F[c] = F.root.map(N[c]).fillna(0).astype(int)
    F["n_LA"], F["n_ME"], F["n_all"] = F.out_LA + F.in_LA, F.out_ME + F.in_ME, F.out_all + F.in_all
    F["flow"] = np.where(F.n_LA < 5, "", np.where(F.out_all < 20, "fragment", np.where(
        F.out_LA >= 0.5 * F.out_all, "centrifugal", "feedforward")))
    F.to_parquet(os.path.join(d, "cartridges_fibers.parquet"), index=False)
    print(f"{len(F):,} fibers of {F.root.nunique():,} roots; seen {F.seen.value_counts().to_dict()}; misfit of the "
          f"tile's own step (seen at both), median {F.side_step.median():.2f} um, <= 3 um {(F.side_step.dropna() <= 3).mean():.2f}")
    print("reaching the lamina (>= 5 sites in LA_R) by kind:")
    for k, g in F.groupby("kind"):
        print(f"   {k:14s} {(g.n_LA >= 5).mean():.2f} of {len(g):,}; median sites in LA {g.n_LA.median():.0f}, all "
              f"{g.n_all.median():.0f}")
    lamina_dir(run)


def tile_dirs(F):
    """per tile the unit direction of its fibers: the mean step between the two slabs of the fibers that fit it"""
    c = F[(F.seen == "both") & (F.side_step <= 3.0)]
    D = c.groupby("tile")[["dx", "dy", "dz"]].mean()
    return D.div(np.linalg.norm(D.to_numpy(float), axis=1), axis=0)


def merge_bundles(B, M, dirs, lat_shared=3.0, lat_free=2.0, reach=12.0, quiet=False):
    """cartridge number per bundle. Two bundles of DIFFERENT tiles are one cartridge when their centres are close
    SIDEWAYS (across the local fiber direction; the slabs of neighbouring tiles are not at the same depth, so the
    centres can lie several um apart along the fibers): <= lat_shared um if they share a root, <= lat_free um if not.
    Until 2026-12-23 a shared root alone merged them: but ~400 of 510 such pairs lay > 4 um apart (99 of them > 40 um:
    roots that hold the lamina axons of several columns, not yet split), which chained columns together (one
    'cartridge' of 39 fibers in 7 tiles) and hid ~1 in 4 cartridges."""
    idx = {b: i for i, b in enumerate(B.bundle)}
    par = list(range(len(B)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    X = B[["x", "y", "z"]].to_numpy(float)
    Dt = dirs.reindex(B.tile).to_numpy(float)
    rset = M.groupby("bundle").root.apply(set).to_dict()
    lat_s, lat_f = [], []
    for i, j in cKDTree(X).query_pairs(reach):
        if B.tile[i] == B.tile[j]:
            continue
        f = Dt[i] + Dt[j]
        if not np.isfinite(f).all():
            f = Dt[i] if np.isfinite(Dt[i]).all() else Dt[j]
        f = f / np.linalg.norm(f)
        dv = X[i] - X[j]
        lat = float(np.linalg.norm(dv - (dv @ f) * f))
        shared = bool(rset[B.bundle[i]] & rset[B.bundle[j]])
        (lat_s if shared else lat_f).append(lat)
        if lat <= (lat_shared if shared else lat_free):
            par[find(j)] = find(i)
    c = np.array([find(i) for i in range(len(B))])
    if not quiet:
        ed = [0, 1, 2, 3, 4, 6, 12]
        for name, v in (("sharing a root", lat_s), ("not sharing one", lat_f)):
            h = np.histogram(v, ed)[0]
            print(f"   bundle pairs of different tiles within {reach:.0f} um, {name}: sideways distance " + ", ".join(
                f"{ed[k]}-{ed[k + 1]} um: {h[k]}" for k in range(len(h))))
    return pd.Series(c).map({v: k + 1 for k, v in enumerate(sorted(set(c)))}).to_numpy()


def cartridges(run="20261206"):
    """One list of cartridges for the whole medulla: the tiles overlap, so bundles of different tiles are merged
    (merge_bundles). Writes cartridges_columns.tsv (cartridge, x, y, z um, n fibers, tiles, labeled types),
    cartridges_column_members.tsv (cartridge, root, label; `several` = the root is a fiber of two or more cartridges,
    i.e. it holds axons of several columns and should be split) and cartridges_split_list.tsv (those roots).
    Then WIRES the run's medulla cells (shape groups of clusters.tsv) by them: per cell its synapses from the
    cartridges' member fibers (the run's synapse table; labeled AND unlabeled members; roots in several cartridges
    left out), the top cartridge, its share, and - the independent position - the bundle nearest to the cell's own
    trunk IN THE SAME SLAB (depth 0.10, in-plane distance; a 3D distance to a centre in another slab is off by the
    fibers' slant). -> cartridges_wiring.tsv"""
    d = run_dir(run)
    B = pd.read_csv(os.path.join(d, "cartridges_bundles.tsv"), sep="\t")
    M = pd.read_csv(os.path.join(d, "cartridges_members.tsv"), sep="\t")
    F = pd.read_parquet(os.path.join(d, "cartridges_fibers.parquet"))
    B["cartridge"] = merge_bundles(B, M, tile_dirs(F))
    M = M.merge(B[["bundle", "cartridge"]], on="bundle")
    Cm = M.drop_duplicates(["cartridge", "root"]).copy()
    Cm["several"] = Cm.groupby("root").cartridge.transform("nunique") >= 2
    C = B.groupby("cartridge").agg(x=("x", "mean"), y=("y", "mean"), z=("z", "mean"), tiles=("tile", "nunique"))
    C["n"] = Cm.groupby("cartridge").size()
    C["types"] = Cm[Cm.label.isin(LAM)].groupby("cartridge").label.apply(lambda s: ",".join(sorted(s)))
    C = C.reset_index()
    C.to_csv(os.path.join(d, "cartridges_columns.tsv"), sep="\t", index=False)
    Cm[["cartridge", "root", "label", "kind", "several"]].to_csv(os.path.join(d, "cartridges_column_members.tsv"),
                                                               sep="\t", index=False)
    sv = Cm[Cm.several].groupby("root").agg(cartridges=("cartridge", "nunique"), label=("label", "first"),
                                            kind=("kind", "first")).sort_values("cartridges", ascending=False)
    cx = C.set_index("cartridge")[["x", "y", "z"]]
    far = Cm[Cm.several].groupby("root").cartridge.apply(
        lambda s: float(max(np.linalg.norm(cx.loc[a] - cx.loc[b]) for a in s for b in s)))
    sv["apart_um"] = far.reindex(sv.index).round(1)      # < ~8 um may be ONE column seen twice, not a merged root
    sv.to_csv(os.path.join(d, "cartridges_split_list.tsv"), sep="\t")
    typed = Cm[Cm.label.isin(LAM)].groupby("cartridge").label.apply(list)
    rep = typed.map(lambda L: max(pd.Series(L).value_counts()) >= 2)
    nn = cKDTree(C[["x", "y", "z"]].to_numpy()).query(C[["x", "y", "z"]].to_numpy(), k=2)[0][:, 1]
    print(f"{len(B)} bundles in {B.tile.nunique()} tiles -> {len(C)} cartridges ({int((C.tiles > 1).sum())} seen in two "
          f"or more tiles); by fibers 1 / 2 / 3+: {(C.n == 1).sum()} / {(C.n == 2).sum()} / {(C.n >= 3).sum()}, "
          f"median {C.n.median():.0f}, most {C.n.max()} (labeled members {int(Cm.label.isin(LAM).sum())}, unlabeled "
          f"{int((~Cm.label.isin(LAM)).sum())}); nearest cartridge median {np.median(nn):.2f} um "
          f"(10-90% {np.percentile(nn, 10):.1f}-{np.percentile(nn, 90):.1f}; closer than 3 um {(nn < 3).sum()})")
    print(f"   cartridges with typed lamina axons: {len(typed)}; with a repeated type {int(rep.sum())} ({rep.mean():.2f})")
    print(f"   roots that are a fiber of two or more cartridges (to split): {len(sv)} (typed {int(sv.label.isin(LAM).sum())}); "
          f"in 2 / 3 / 4+ cartridges: {(sv.cartridges == 2).sum()} / {(sv.cartridges == 3).sum()} / "
          f"{(sv.cartridges >= 4).sum()}; their cartridges > 8 um apart {(sv.apart_um > 8).sum()}, > 20 um "
          f"{(sv.apart_um > 20).sum()} -> cartridges_split_list.tsv")

    # ---- wiring
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    grp = K.set_index("cell").cluster.replace({"c01": "Mi1-like", "c09": "Mi1-like"})
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    S = S.assign(pre=S.pre.astype(np.int64), post=S.post.astype(str))
    one = Cm[~Cm.several]
    c_of = one.drop_duplicates("root").set_index("root").cartridge
    lab_of = one.drop_duplicates("root").set_index("root").label.fillna("")
    S = S[S.pre.isin(c_of.index) & S.post.isin(grp.index)]
    S = S.assign(cartridge=S.pre.map(c_of).to_numpy(), labeled=S.pre.map(lab_of).isin(LAM).to_numpy())
    print(f"synapses from cartridge members onto the shape-group cells: {len(S):,} ({S.labeled.mean():.0%} from labeled "
          f"members, {1 - S.labeled.mean():.0%} from unlabeled)")
    W = S.groupby(["post", "cartridge"]).size().rename("syn").reset_index()
    tot = W.groupby("post").syn.sum()
    top = W.sort_values("syn", ascending=False).drop_duplicates("post").set_index("post")
    # the cells' own trunks in the depth-0.10 slabs: the nearest bundles in the same slab, in the slab plane
    P = pd.read_parquet(os.path.join(d, "cartridges_profiles.parquet"))
    t = P[(P.span >= TR.TRUNK["span"]) & (P.area_um2 >= TR.TRUNK["area"]) & (P.group != "") & (P.depth == DEPTHS[0])]
    t = t.assign(r=np.hypot(t.p1, t.p2)).sort_values("r").drop_duplicates("root")     # the tile it is most central in
    tpos = t.assign(root=t.root.astype(str)).set_index("root")[["tile", "p1", "p2"]]
    trees = {tile: (cKDTree(g[["p1", "p2"]].to_numpy(float)), g.cartridge.to_numpy()) for tile, g in B.groupby("tile")}
    rows = []
    for cell, n in tot.items():
        if n < 5:
            continue
        r = dict(cell=cell, group=grp[cell], syn=int(n), top_cartridge=int(top.cartridge[cell]),
                 share_top=float(top.syn[cell] / n), cartridges=int((W.post == cell).sum()))
        if cell in tpos.index and tpos.tile[cell] in trees:
            tr, cart = trees[tpos.tile[cell]]
            dd_, j = tr.query(tpos.loc[cell, ["p1", "p2"]].to_numpy(float), k=min(6, len(cart)))
            dd_, j = np.atleast_1d(dd_), np.atleast_1d(j)
            near = list(dict.fromkeys(cart[j].tolist()))[:3]              # the 3 nearest CARTRIDGES
            r.update(trunk_nearest=int(near[0]), to_nearest_um=float(dd_[0]),
                     top_is_nearest=bool(near[0] == r["top_cartridge"]), top_in_3=bool(r["top_cartridge"] in near))
        rows.append(r)
    Wc = pd.DataFrame(rows)
    Wc.to_csv(os.path.join(d, "cartridges_wiring.tsv"), sep="\t", index=False)
    print(f"cells with >= 5 synapses from cartridge members: {len(Wc):,}; with a trunk in the distal slabs "
          f"{int(Wc.to_nearest_um.notna().sum()):,}")
    rng = np.random.default_rng(0)
    print("group      cells  syn  share from the top cartridge  cartridges giving | with a trunk: top = nearest to the "
          "trunk (chance), top among the 3 nearest")
    for g, s in list(Wc.groupby("group")) + [("all", Wc)]:
        if len(s) < 15:
            continue
        v = s.dropna(subset=["to_nearest_um"])
        v = v[v.to_nearest_um <= 6.0]          # the trunk lies where cartridges were found
        ch = np.mean([(rng.permutation(v.top_cartridge.to_numpy()) == v.trunk_nearest.to_numpy()).mean()
                      for _ in range(500)]) if len(v) else np.nan
        print(f"{g:9s} {len(s):5d} {s.syn.median():4.0f}  {s.share_top.median():.2f}  {s.cartridges.median():.0f} | "
              f"{len(v):4d}: {v.top_is_nearest.mean():.2f} ({ch:.2f}), {v.top_in_3.mean():.2f}")


FLY_EXTRA = ["L3", "L4", "L5", "R7y", "R7p", "R7d", "R8y", "R8p", "R8d", "R7", "R8", "C2", "T1", "Lawf1", "Lawf2"]


def fly_fetch():
    """THE FLY CONTROL, data (neuPrint optic-lobe:v1.1, not CAVE; serial, PAUSE apart): in the cached 30 um patch of
    trunks.fly_fetch (522 skeletons: L1, L2, C3, Mi1, Mi4, Mi9, Tm1, Tm2, Tm9, Tm20 of 57 columns) add the other
    fibers that pass the distal medulla from / to the lamina in those columns (FLY_EXTRA: L3-L5, R7, R8, C2, T1; Lawf
    where they have a column), and for every pool cell its synapse counts in the lamina (roiInfo LA(R) pre / post)
    and in all. -> figures/motion/fly/cartridge_cells.tsv (id, type, hex1, hex2, out_LA, in_LA, out_all, in_all),
    skeletons added to trunk_skels.pkl"""
    from fly_gather import PAUSE, nc
    d = run_dir("fly")
    p = os.path.join(d, "trunk_skels.pkl")
    cache = pickle.load(open(p, "rb"))
    cc = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t").set_index("id")
    have = [i for i in cache["skel"] if i in cc.index]
    cols = set(zip(cc.hex1[have].astype(int), cc.hex2[have].astype(int)))
    c = nc()
    time.sleep(PAUSE)
    types = sorted(set(cc.type[have])) + FLY_EXTRA
    Q = c.fetch_custom(f"MATCH (n:Neuron) WHERE n.type IN {types} RETURN n.bodyId AS id, n.type AS type, "
                       "n.assignedOlHex1 AS hex1, n.assignedOlHex2 AS hex2, n.pre AS out_all, n.post AS in_all, "
                       "n.roiInfo AS roi")
    Q = Q.dropna(subset=["hex1", "hex2"])
    Q = Q[[(int(a), int(b)) in cols for a, b in zip(Q.hex1, Q.hex2)]].copy()
    roi = Q.roi.map(lambda t: json.loads(t).get("LA(R)", {}) if isinstance(t, str) else (t or {}).get("LA(R)", {}))
    Q["out_LA"] = roi.map(lambda r: r.get("pre", 0)).astype(int)
    Q["in_LA"] = roi.map(lambda r: r.get("post", 0)).astype(int)
    Q = Q.drop(columns="roi")
    Q.to_csv(os.path.join(d, "cartridge_cells.tsv"), sep="\t", index=False)
    print(f"fly patch: {len(cols)} columns, {len(Q)} pool cells: " + ", ".join(f"{k} {v}" for k, v in Q.type.value_counts().items()))
    todo = [int(i) for i in Q.id if int(i) not in cache["skel"]]
    for k, i in enumerate(todo):
        time.sleep(PAUSE)
        try:
            s = c.fetch_skeleton(i, format="pandas")
            cache["skel"][i] = pd.DataFrame({"node": s.rowId.to_numpy(), "parent": s.link.to_numpy(),
                                             "x": s.x.to_numpy() * TR.FLY_NM, "y": s.y.to_numpy() * TR.FLY_NM,
                                             "z": s.z.to_numpy() * TR.FLY_NM, "radius": s.radius.to_numpy() * TR.FLY_NM})
        except Exception as e:
            print(f"  skeleton {i} failed: {str(e)[:80]}", flush=True)
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            print(f"  skeletons {k + 1} / {len(todo)}", flush=True)
            pickle.dump(cache, open(p, "wb"))
    pickle.dump(cache, open(p, "wb"))
    print(f"  cached {p} ({len(cache['skel'])} skeletons)")


def _fly_crossings(d):
    """every pool cell that crosses both distal depths: position at depth 0.10 (p1, p2, um in the patch plane), the
    sideways step to depth 0.16, and the cell's type / column / synapse counts (cartridge_cells.tsv)"""
    import ct1_terminals as CT
    F, _ = TR.fly_homes()
    cache = pickle.load(open(os.path.join(d, "trunk_skels.pkl"), "rb"))
    Q = pd.read_csv(os.path.join(d, "cartridge_cells.tsv"), sep="\t").set_index("id")
    c0 = np.asarray(cache["centre"], float)
    cref = CT.slide(F, c0[None], 0.5)[0]
    a = F.normal(cref[None])[0]
    e1 = np.cross(a, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    pos = {}
    for dep in DEPTHS:
        s = float((CT.slide(F, c0[None], dep)[0] - cref) @ a)
        for cell, sk in cache["skel"].items():
            if cell not in Q.index:
                continue
            N = sk[["x", "y", "z"]].to_numpy(float)
            idx = pd.Series(np.arange(len(sk)), index=sk.node.to_numpy())
            par = idx.reindex(sk.parent.to_numpy()).to_numpy()
            ok = ~np.isnan(par)
            i, j, rad = np.where(ok)[0], par[ok].astype(int), sk.radius.to_numpy()
            hh = (N - cref) @ a - s
            x = np.where(hh[i] * hh[j] < 0)[0]
            if not len(x):
                continue
            kk = x[int(np.argmax(rad[i[x]] + rad[j[x]]))]
            t = hh[i[kk]] / (hh[i[kk]] - hh[j[kk]])
            pt = N[i[kk]] + t * (N[j[kk]] - N[i[kk]]) - cref
            pos[(cell, dep)] = (float(pt @ e1), float(pt @ e2))
    rows = []
    for cell in Q.index:
        if (cell, DEPTHS[0]) in pos and (cell, DEPTHS[1]) in pos:
            p, q = pos[(cell, DEPTHS[0])], pos[(cell, DEPTHS[1])]
            rows.append(dict(cell=cell, p1=p[0], p2=p[1], side_step=float(np.hypot(p[0] - q[0], p[1] - q[1]))))
    R = pd.DataFrame(rows).join(Q, on="cell")
    return R


def fly(keep=1.0, noise=0.0, seed=0, quiet=False, also=(), min_n=3, spacing=7.7, noisy=1.0):
    """THE FLY CONTROL, test: the Aedes pipeline on the fly patch, against the published columns.
    Fibers = cells whose skeleton crosses BOTH distal depths (0.10, 0.16; thickest crossing, <= 3 um sideways). Label-
    free selection as in Aedes: reaches the lamina (>= 5 sites in LA(R)) and feed-forward (< 50% of outputs in the
    lamina, >= 20 outputs). Bundles = average-linkage clusters of the depth-0.10 positions, cut at the dip of the pair
    distances, >= 3 fibers. Scored with the published columns (never used to find the bundles): a bundle is PURE when
    all its fibers are of one column; a column is FOUND when a pure bundle holds most of its selected fibers.
    Wiring (figures/motion/fly/wiring_lamina.parquet: L1-L5 -> medulla types): a cell's top bundle = the bundle of its
    own published column? Degraded runs: keep = share of fibers kept at random (unsegmented axons), noise = um of
    position jitter. Returns a dict of the scores"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.ndimage import gaussian_filter1d
    d = run_dir("fly")
    rng = np.random.default_rng(seed)
    pf = os.path.join(d, "cartridge_fly_fibers.tsv")
    if os.path.exists(pf):
        R = pd.read_csv(pf, sep="\t")
    else:
        R = _fly_crossings(d)
        R.to_csv(pf, sep="\t", index=False)
    R = R[(R.side_step <= 3.0) & (np.hypot(R.p1, R.p2) <= TR.FLY_R)]
    R["flow"] = np.where(R.out_LA + R.in_LA < 5, "", np.where(R.out_all < 20, "fragment", np.where(
        R.out_LA >= 0.5 * R.out_all, "centrifugal", "feedforward")))
    if not quiet:
        print(f"FLY control: {len(R)} fibers cross both depths within the patch; by type and label-free class:")
        print("   " + pd.crosstab(R.type, R.flow.replace("", "no lamina sites")).to_string().replace("\n", "\n   "))
    # The fly volume holds only part of the lamina (LA(R) sites on 31 of 57 L1, 26 L2, 19 L3, 0 L5 / C2 / C3 here;
    # L4, R7, R8 have no published column), so the label-free rule cannot select there. Where the lamina IS in the
    # volume it agrees with the types (every L1 / L2 / L3 with lamina sites is feed-forward, T1 has no outputs), so
    # the selection is emulated BY TYPE: the feed-forward lamina fibers with a column = L1, L2, L3, L5; `also` lets
    # other fibers in (C2, C3, T1: what a leaky selection would add).
    G = R[R.type.isin(["L1", "L2", "L3", "L5", *also])].copy()
    if keep < 1.0:
        G = G[rng.random(len(G)) < keep]
    if noise > 0:        # `noisy` = the share of fibers that get the jitter (Aedes: the fibers seen at one depth only)
        who = (rng.random(len(G)) < noisy)[:, None]
        G[["p1", "p2"]] = G[["p1", "p2"]].to_numpy() + np.where(who, rng.normal(0, noise, (len(G), 2)), 0.0)
    Qp = G[["p1", "p2"]].to_numpy(float)
    pr = cKDTree(Qp).query_pairs(12.0, output_type="ndarray")
    dd = np.linalg.norm(Qp[pr[:, 0]] - Qp[pr[:, 1]], axis=1)
    h, ed = np.histogram(dd, bins=np.arange(0, 12.01, 0.25))
    ctr = 0.5 * (ed[1:] + ed[:-1])
    hs = gaussian_filter1d(h / np.maximum(ctr, 0.1), 1.5)
    w = (ctr > 1.0) & (ctr < 5.0)
    cut = float(ctr[w][np.argmin(hs[w])])
    G["b"] = accept(Qp, cut, int(min_n), 0.7 * float(spacing))
    G["col"] = list(zip(G.hex1.astype(int), G.hex2.astype(int)))
    big = G[G.b > 0]
    Bn = big.groupby("b").agg(n=("cell", "size"), cols=("col", "nunique"), col=("col", lambda s: s.value_counts().index[0]),
                              p1=("p1", "mean"), p2=("p2", "mean"))
    pure = Bn[Bn.cols == 1]
    inner = {c for c, g in G.groupby("col") if np.hypot(g.p1.mean(), g.p2.mean()) <= TR.FLY_R - 6}
    percol = G[G.col.isin(inner)].groupby("col").size()
    found = split = 0
    for c, n in percol.items():
        m = big[(big.col == c)].b.value_counts()
        if len(m) and m.index[0] in pure.index and m.iloc[0] > 0.5 * n:
            found += 1
        split += int(len(m) > 1)                      # the column's fibers sit in two or more bundles
    nn = cKDTree(Bn[["p1", "p2"]].to_numpy()).query(Bn[["p1", "p2"]].to_numpy(), k=2)[0][:, 1] if len(Bn) > 2 else [np.nan]
    # wiring
    Wl = pd.read_parquet(os.path.join(d, "wiring_lamina.parquet"))
    b_of = big.set_index("cell").b
    bcol = Bn.col
    S = Wl[Wl.pre.isin(b_of.index)].dropna(subset=["h1", "h2"])
    S = S.assign(b=S.pre.map(b_of).to_numpy())
    Wb = S.groupby(["post", "post_type", "h1", "h2", "b"]).w.sum().reset_index()
    tot = Wb.groupby("post").w.sum()
    top = Wb.sort_values("w", ascending=False).drop_duplicates("post")
    top = top[top.post.map(tot) >= 5]
    top = top[np.array([(int(x), int(y)) in inner for x, y in zip(top.h1, top.h2)], dtype=bool)]
    top = top[top.post_type.isin(["Mi1", "Mi9", "C3", "T1", "Tm1", "Tm2", "Tm9", "Tm20"])]
    right = np.array([bcol[b] == (int(x), int(y)) for b, x, y in zip(top.b, top.h1, top.h2)])
    out = dict(keep=keep, noise=noise, fibers=len(G), cut=cut, bundles=len(Bn), pure=float((Bn.cols == 1).mean()) if len(Bn) else np.nan,
               inner_columns=len(percol), found=found / max(len(percol), 1), split=split / max(len(percol), 1),
               min_n=int(min_n), spacing=float(np.median(nn)),
               wired_cells=len(top), wiring_exact=float(right.mean()) if len(top) else np.nan,
               share_top=float((top.w / top.post.map(tot)).median()) if len(top) else np.nan)
    if not quiet:
        print(f"   feed-forward lamina-reaching fibers: {len(G)} ({G.type.value_counts().to_dict()})")
        print("   pair density per ring area by distance (relative): " + " ".join(f"{c:.1f}:{v / hs.max():.2f}" for c, v in zip(ctr[1::2], hs[1::2])))
        print(f"   cut {cut:.2f} um; bundles of >= 3: {len(Bn)}, pure (one column) {out['pure']:.2f}, fibers per bundle "
              f"median {Bn.n.median():.0f}; nearest bundle {out['spacing']:.2f} um; inner columns {len(percol)}, found as one "
              f"pure bundle {out['found']:.2f}")
        print(f"   WIRING: {len(top)} columnar cells of inner columns with >= 5 synapses from bundle members: top bundle = "
              f"own published column {out['wiring_exact']:.2f}; share of lamina input from the top bundle {out['share_top']:.2f}")
    return out


def fly_degraded():
    """the fly control at Aedes-like quality: a share of the fibers missing, positions jittered (5 seeds each), for
    bundles of >= 3 fibers and with pairs / single fibers taken too (accept: >= 0.7 spacings from a taken bundle).
    pure = bundles holding one column; found = columns whose fibers are mostly in one pure bundle; split = columns
    whose fibers sit in two or more bundles (a column counted twice)"""
    rows = []
    for min_n in (3, 2, 1):
        for keep, noise, also in ((1.0, 0.0, ()), (0.8, 0.0, ()), (0.6, 0.0, ()), (0.4, 0.0, ()), (1.0, 1.0, ()),
                                  (0.6, 0.5, ()), (0.6, 1.0, ()), (0.6, 0.5, ("C2", "C3", "T1"))):
            r = pd.DataFrame([fly(keep, noise, seed, quiet=True, also=also, min_n=min_n)
                              for seed in range(5 if (keep < 1 or noise > 0) else 1)]).mean(numeric_only=True)
            r["leak"] = "+".join(also)
            rows.append(r)
    O = pd.DataFrame(rows)
    O.to_csv(os.path.join(run_dir("fly"), "cartridge_fly_degraded.tsv"), sep="\t", index=False)
    print(O[["min_n", "keep", "noise", "leak", "fibers", "bundles", "pure", "found", "split", "wired_cells",
             "wiring_exact", "share_top"]].round(2).to_string(index=False))


def lamina_dir(run="20261206"):
    """prints the direction (`flow`, set in lamina_reach) of the lamina-reaching roots against the labeled L1-L5 /
    R7 / R8, and how the feed-forward ones were seen"""
    d = run_dir(run)
    F = pd.read_parquet(os.path.join(d, "cartridges_fibers.parquet"))
    r = F[F.n_LA >= 5].drop_duplicates("root")
    print(f"{len(r):,} lamina-reaching roots: {r.flow.value_counts().to_dict()}")
    print("   by label (L1-L5, R7, R8) and by kind:")
    print(pd.crosstab(r.label.where(r.label.isin(LAM), r.kind), r.flow).to_string())
    ff = F[F.flow == "feedforward"]
    print(f"   feed-forward fibers (tile x root): {len(ff):,}, seen {ff.seen.value_counts().to_dict()}")


OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def link(run="20261206", tile=None, n_bundles=12, gap=15.0):
    """a Spelunker link (README scene, faab.nglink) of the n_bundles label-free bundles nearest the middle of one
    tile (default: the tile whose bundles hold the most labeled lamina axons): the fibers of each bundle in one color
    (Okabe-Ito, cycling), a short line along the column axis through each bundle centre at depth 0.10. Roots are the
    run checkpoint's; one read-only is_latest_roots call, then one get_latest_roots per outdated root, `gap` s apart
    (a root that split into several is left out). Writes TMP/<stamp>_cartridge_bundles_<tile>_ng.txt"""
    import datetime as dt
    import caveclient
    from faab import nglink
    from faab.clients.cave import DATASTACK, throttle
    from faab.config import TMP
    VIEW = np.array([16.0, 16.0, 45.0])
    d = run_dir(run)
    B = pd.read_csv(os.path.join(d, "cartridges_bundles.tsv"), sep="\t")
    M = pd.read_csv(os.path.join(d, "cartridges_members.tsv"), sep="\t")
    T = pd.read_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t")
    if tile is None:
        tile = B.groupby("tile").lamina.sum().idxmax()
    b = B[B.tile == tile].copy()
    b["r"] = np.hypot(b.p1, b.p2)
    b = b.sort_values("r").head(int(n_bundles))
    m = M[M.bundle.isin(b.bundle)]
    ids = np.array(sorted(set(m.root.astype(np.int64))), dtype=np.int64)
    client = caveclient.CAVEclient(DATASTACK)
    t = throttle(time.time() - 60, gap)
    latest = np.asarray(client.chunkedgraph.is_latest_roots(ids)).astype(bool)
    now = dict(zip(ids.tolist(), ids.tolist()))
    print(f"tile {tile}: {len(b)} bundles nearest its middle, {len(ids)} fibers; roots still current {int(latest.sum())}",
          flush=True)
    for r in ids[~latest].tolist():
        t = throttle(t, gap)
        new = np.asarray(client.chunkedgraph.get_latest_roots(r)).astype(np.int64).tolist()
        now[r] = new[0] if len(new) == 1 else -1
    ax = T[(T.tile == tile) & (T.depth == DEPTHS[0])].iloc[0][["ax", "ay", "az"]].to_numpy(float)
    neurons, lines = [], []
    for i, (_, bb) in enumerate(b.iterrows()):
        s = m[m.bundle == bb.bundle]
        cur = list(dict.fromkeys(str(now[int(r)]) for r in s.root if now[int(r)] > 0))
        typed = sorted(x for x in s.label.fillna("") if x)
        what = (", ".join(typed) + (f" + {len(s) - len(typed)} untyped" if len(s) > len(typed) else "")) if typed \
            else f"{len(s)} untyped"
        neurons.append({"name": f"bundle {i + 1}: {len(s)} fibers ({what})", "color": OKABE[i % 7], "ids": cur})
        c = bb[["x", "y", "z"]].to_numpy(float)
        p0, p1 = np.round((c - 3 * ax) * 1000 / VIEW).astype(int), np.round((c + 3 * ax) * 1000 / VIEW).astype(int)
        lines.append([[int(v) for v in p0], [int(v) for v in p1]])
    home = np.round(b[["x", "y", "z"]].to_numpy(float).mean(0) * 1000 / VIEW).astype(int)
    spec = {"neurons": neurons,
            "annotations": [{"name": "bundle centers (6 um along the column, distal medulla)", "color": "#FFFFFF",
                             "lines": lines}],
            "meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"]}], "layout": "xy-3d", "image": True,
            "position": [int(v) for v in home], "scale": 9000, "compact": True, "select": neurons[0]["name"]}
    url = nglink.to_url(nglink.build(spec))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dd%H%M%StUTC")
    out = os.path.join(TMP, f"{stamp}_cartridge_bundles_{tile}_ng.txt")
    open(out, "w").write(url + "\n")
    print(f"   {sum(len(n['ids']) for n in neurons)} fibers in {len(neurons)} layers; {len(url):,} characters -> {out}")
    for n in neurons:
        print("   " + n["name"])


if __name__ == "__main__":
    {"tiles": tiles, "restack": restack, "fetch": fetch, "profiles": profiles, "bundles": bundles,
     "lamina_reach": lamina_reach, "lamina_dir": lamina_dir, "cartridges": cartridges,
     "link": link, "fly_fetch": fly_fetch, "fly": fly, "fly_degraded": fly_degraded}[sys.argv[1]](*sys.argv[2:])
