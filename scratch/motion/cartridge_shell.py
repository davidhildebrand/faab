"""Cartridge (column) centres of the right medulla on CURVED SHELLS under its outer face (David 2026-12-23: "For the
lamina column checks, maybe instead of using flat slabs one could use a curved surface?" ... "Yes, go ahead with the
curved shell."). Replaces the flat tiles of cartridges.py: a 40 um flat slab cut the medulla from outside its outer
face to 15-18 um below it, the axons come in slanted near the face, so one axon was seen at two places in
neighbouring tiles and counted as two columns (21 of 24 typed lamina cells on the 'split list' were that).

A shell = all voxels whose distance to the outer face of the ME_R mesh (the faces that look toward the lamina, the
largest connected patch of them) is within THICK / 2 of a level, and that lie under the face, not around its rim
(inward distance >= RIM x distance). One continuous surface per level: no tiles, no merging, no double counting.
Levels: 1, 4, 7 and 10 um (the flat slabs' centres sat a median 5 and 9 um below the face; typed lamina axons
thin out past ~12 um; 1 um was added later the same day: David 2026-12-23, "Go ahead with the shallower shell.").

fetch     every storage chunk a shell crosses is read ONCE from cloud storage (no CAVE) and masked to the three
          shells; the distance is computed on a grid of nodes (GRID voxels apart) and interpolated. Per supervoxel
          and level: voxels, sums of position and its products, of the height in the shell; touching supervoxels
          (within and across chunks). Saved in blocks (shell_parts/), a rerun goes on. Then supervoxels of >=
          MIN_SV voxels are named: first from the names cartridges.py already holds for the same checkpoint, the
          rest with batched read-only get_roots calls CAVE_GAP s apart (on an error wait 180 s, one retry, stop).
profiles  per level: a profile = touching supervoxels of one root; centroid, area, in-plane long / short axis
          (across the local shell normal), span of the shell's thickness. -> shell_profiles.parquet
fibers    a fiber = a trunk-like profile at the reference level REF = 4 um, followed up to 1 um and down to 7 and
          10 um through the same root's trunk-like profiles where the local step field (median step of the 30
          nearest one-to-one links) puts them (misfit <= LINK um); then the synaptic sites per root
          (cartridges.root_sites, local snapshot) and the direction of flow (as cartridges.lamina_reach). Uses ALL
          segments. -> shell_fibers.parquet
columns   feed-forward lamina-reaching fibers (`select`: the incoming axons = profiles followed up to the 1 um
          shell, else a root's main profile), average-linkage clusters of their positions at REF over the whole
          shell at once, cut at the dip of the pair distances (cartridges.accept); labels only check. Writes
          shell_columns.tsv, shell_column_members.tsv, shell_several.tsv (roots that are a fiber of two or more
          columns) and the wiring of the run's medulla cells, shell_wiring.tsv.
link      Spelunker link: every column centre as a short line, the fibers of the columns nearest one point.
RESULT 2026-12-23 (run 20261206; 4,892 chunks and 98 get_roots calls in two reads, no failures): 622 columns (1 / 2 /
3+ fibers: 126 / 89 / 407), even map, no hole, no tile pattern, none closer than 3 um; the columns hold together at
the other three levels (fibers of one column 1.5-1.8 um apart, of neighbouring columns 6.8-7.6 um); typed L1-L5 in a
column 634 of 739 (L1 83 / 116); a repeated type in 16% of typed columns; roots in two or more columns 42 (flat
tiles: 269). Of the 24 typed cells on the flat 'split list' none of the 21 with one medulla arbor is left.
WHY 4 um AND NOT 1 um: at 1 um more typed cells are caught (672 / 739, L1 100 / 116) but neighbouring columns are
not yet apart (a repeated type in 29% of typed columns, 565 columns). WHY THE 1 um SHELL: at 4 um a lamina cell has
branches of its terminal as well as its axon; only the axon comes down from 1 um (without it 136-472 roots sat in
several columns). COUNT: the 1 um and 4 um columns agree one to one for 84-89%; where one 1 um column maps onto two
4 um columns and both are typed, 28 of 32 pairs share a type = two real columns, so over-splitting is rare. Open:
the 126 single-fiber and 89 two-fiber columns cannot be checked that way.
Usage: cartridge_shell.py fetch | profiles | fibers | columns | link  [RUN]"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
import trunks as TR  # noqa: E402
import cartridges as CT  # noqa: E402

LEVELS = (1.0, 4.0, 7.0, 10.0)   # um below the outer face of the ME_R mesh (1 um added 2026-12-23: above the
#                                  L1 terminals, to tell an axon coming in from a branch of a terminal)
REF = 4.0                   # the level the columns are found at (the L1 / L2 axons end below it)
THICK = 1.0                 # um, thickness of a shell
RIM = 0.8                   # inward distance / distance: under the face, not around its rim
GRID = (16, 16, 8)          # voxels between the nodes the distance is computed at (0.5 x 0.5 x 0.36 um)
BLOCK = 250                 # chunks per saved block
MIN_SV = TR.MIN_SV
CAVE_GAP = TR.CAVE_GAP
LINK = 3.0                  # um: a link between two levels fits the local step field
DEDUP = 3.0                 # um: two profiles of one root this close at the reference level are one fiber
REACH = 8.0                 # um: farthest a root's profile at the next level is looked for (3 um deeper)
NST = 12                    # n, x, y, z, xx, yy, zz, xy, xz, yz, h, hh


def surface(n=300000, seed=0, quiet=False):
    """(points [n, 3] um sampled on the outer face of ME_R, inward unit normals, origin um)"""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from faab import ol_meshes
    v, f = ol_meshes.mesh("ME_R")
    la = ol_meshes.mesh("LA_R")[0] / 1000.0
    m = trimesh.Trimesh(v / 1000.0, f, process=True)
    m.fix_normals()
    tc = m.triangles_center
    to = la[cKDTree(la).query(tc)[1]] - tc
    sgn = np.einsum("ij,ij->i", m.face_normals, to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9))
    outer = sgn > 0.2
    adj = m.face_adjacency
    adj = adj[outer[adj[:, 0]] & outer[adj[:, 1]]]
    G = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(len(m.faces), len(m.faces)))
    _, comp = connected_components(G, directed=False)
    area = pd.Series(m.area_faces[outer]).groupby(comp[outer]).sum().sort_values(ascending=False)
    big = outer & (comp == area.index[0])
    pts, fid = trimesh.sample.sample_surface(m, n, face_weight=m.area_faces * big, seed=seed)
    if not quiet:
        print(f"outer face of ME_R: {int(outer.sum()):,} mesh faces in {len(area)} patches; the largest holds "
              f"{area.iloc[0]:,.0f} of {area.sum():,.0f} um2 (the others are left out); {n:,} sample points", flush=True)
    return np.asarray(pts, float), -m.face_normals[fid], m.centroid.copy()


class Depth:
    """distance below the outer face (um) and the rim measure (inward distance - RIM x distance, > 0 = under it)"""

    def __init__(self, quiet=False):
        self.P, self.N, self.o = surface(quiet=quiet)
        self.tree = cKDTree(self.P)

    def __call__(self, X):
        X = np.asarray(X, float).reshape(-1, 3)
        dd, j = self.tree.query(X)
        s = np.einsum("ij,ij->i", X - self.P[j], self.N[j])
        return dd, s - RIM * dd

    def normal(self, X):
        """unit vector pointing deeper (away from the nearest face point; the face normal where that is too close)"""
        X = np.asarray(X, float).reshape(-1, 3)
        dd, j = self.tree.query(X)
        v = X - self.P[j]
        v = np.where(dd[:, None] > 0.5, v / np.maximum(dd[:, None], 1e-9), self.N[j])
        return v


def _up(D, shape):
    """trilinear: values at the nodes (every GRID voxels, from index 0) -> values at the voxel centres"""
    for ax in range(3):
        t = (np.arange(shape[ax]) + 0.5) / GRID[ax]
        i0 = np.clip(np.floor(t).astype(int), 0, D.shape[ax] - 2)
        w = (t - i0).astype(np.float32)
        sh = [1, 1, 1]
        sh[ax] = -1
        w = w.reshape(sh)
        D = np.take(D, i0, axis=ax) * (1 - w) + np.take(D, i0 + 1, axis=ax) * w
    return D


def _sparse(A):
    i = np.flatnonzero(A)
    return i.astype(np.int32), A.ravel()[i]


def _face_pairs(a, b):
    """touching pairs across a chunk face from two sparse faces (flat indices, labels)"""
    ia, ib = np.intersect1d(a[0], b[0], assume_unique=True, return_indices=True)[1:]
    return TR.pairs_of(a[1][ia], b[1][ib])


def _parts_dir(d, name="shell_parts"):
    p = os.path.join(d, name)
    os.makedirs(p, exist_ok=True)
    return p


def read_shells(d, vol, res, off, cs, limit=None, start=0, levels=LEVELS, parts_name="shell_parts"):
    """reads the chunks; block files in shell_parts/ (block_NNNN.pkl: per level sv, stat, pairs of its chunks;
    edge.pkl: the open chunk faces + the chunks done + counts). Returns the list of block files. limit / start: read
    only `limit` chunks from position `start` of the list (a test)."""
    um = res / 1000.0
    dep = Depth()
    o = dep.o
    lo_um, hi_um = dep.P.min(0) - (max(levels) + 2), dep.P.max(0) + (max(levels) + 2)
    k0 = np.floor((lo_um / um - off) / cs).astype(int)
    k1 = np.floor((hi_um / um - off) / cs).astype(int)
    G = np.stack(np.meshgrid(*[np.arange(k0[k], k1[k] + 1) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    hd = 0.5 * np.linalg.norm(cs * um)
    dd, rim = dep((off + (G + 0.5) * cs) * um)
    near = np.zeros(len(G), bool)
    for L in levels:
        near |= np.abs(dd - L) <= THICK / 2 + hd
    near &= rim > -2 * hd
    todo = [tuple(int(x) for x in g) for g in G[near]]            # sorted by i, then j, then k
    parts = _parts_dir(d, parts_name)
    ep = os.path.join(parts, "edge.pkl")
    st = pickle.load(open(ep, "rb")) if os.path.exists(ep) else dict(
        done=set(), edge={}, read=0, skipped=0, failed=[], vox={L: 0 for L in levels}, bg={L: 0 for L in levels}, blocks=0)
    print(f"chunks that may cross a shell: {len(todo):,} (of {len(G):,} around the face); done before {len(st['done']):,}",
          flush=True)
    nodes = [np.arange(0, cs[k] + 1, GRID[k]) for k in range(3)]
    acc = {L: dict(sv=[], stat=[], pairs=[]) for L in levels}
    t0, n_new = time.time(), 0

    def save_block():
        out = {}
        for L in levels:
            a = acc[L]
            out[L] = dict(sv=np.concatenate(a["sv"]) if a["sv"] else np.zeros(0, np.int64),
                          stat=np.vstack(a["stat"]) if a["stat"] else np.zeros((0, NST)),
                          pairs=np.vstack(a["pairs"]) if a["pairs"] else np.zeros((0, 3), np.int64))
            acc[L] = dict(sv=[], stat=[], pairs=[])
        st["blocks"] += 1
        pickle.dump(out, open(os.path.join(parts, f"block_{st['blocks']:04d}.pkl"), "wb"))
        pickle.dump(st, open(ep, "wb"))

    for q, (i, j, k) in enumerate(todo):
        if (i, j, k) in st["done"] or q < start:
            continue
        if limit is not None and n_new >= limit:
            break
        lo = off + np.array([i, j, k]) * cs
        ng = np.stack(np.meshgrid(*[(lo[a] + nodes[a]) * um[a] for a in range(3)], indexing="ij"), -1)
        dn, rn = dep(ng.reshape(-1, 3))
        dn, rn = dn.reshape(ng.shape[:3]), rn.reshape(ng.shape[:3])
        # a voxel is within 0.41 um of a node; the distance changes by <= 1 per um, the rim measure by <= 1.8
        cross = [L for L in levels if ((np.abs(dn - L) <= THICK / 2 + 0.45) & (rn > -0.8)).any()]
        st["done"].add((i, j, k))
        n_new += 1
        if not cross:
            st["skipped"] += 1
        else:
            arr = None
            for attempt in range(3):
                try:
                    arr = np.asarray(vol[lo[0]:lo[0] + cs[0], lo[1]:lo[1] + cs[1], lo[2]:lo[2] + cs[2]]).squeeze()
                    break
                except Exception as e:
                    print(f"    chunk {(i, j, k)} attempt {attempt + 1} failed: {str(e)[:80]}", flush=True)
                    time.sleep(10)
            if arr is None:
                st["failed"].append((i, j, k))
            else:
                st["read"] += 1
                D = _up(dn.astype(np.float32), cs)
                R = _up(rn.astype(np.float32), cs)
                axs = [(lo[a] + np.arange(cs[a]) + 0.5) * um[a] - o[a] for a in range(3)]
                for L in cross:
                    inside = (np.abs(D - L) <= THICK / 2) & (R > 0)
                    if not inside.any():
                        continue
                    st["vox"][L] += int(inside.sum())
                    Lb = np.where(inside, arr, 0)
                    m = Lb != 0
                    st["bg"][L] += int(inside.sum() - m.sum())
                    ii = np.nonzero(m)
                    lab, inv = np.unique(Lb[m], return_inverse=True)
                    x, y, z, h = axs[0][ii[0]], axs[1][ii[1]], axs[2][ii[2]], (D[m] - L).astype(float)
                    w = [None, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z, h, h * h]
                    acc[L]["sv"].append(lab.astype(np.int64))
                    acc[L]["stat"].append(np.stack([np.bincount(inv, weights=v, minlength=len(lab)) for v in w], axis=1))
                    Lc = Lb[tuple(slice(int(v.min()), int(v.max()) + 1) for v in ii)]      # the box that holds the shell
                    for a in range(3):
                        sl = lambda i0, i1: tuple(slice(i0, i1) if z_ == a else slice(None) for z_ in range(3))  # noqa: E731
                        if Lc.shape[a] > 1:
                            acc[L]["pairs"].append(TR.pairs_of(Lc[sl(0, Lc.shape[a] - 1)], Lc[sl(1, Lc.shape[a])]))
                        nb = [i, j, k]
                        nb[a] -= 1
                        low = st["edge"].pop((L, nb[0], nb[1], nb[2], a), None)     # the chunk before, its high face
                        if low is not None:
                            acc[L]["pairs"].append(_face_pairs(low, _sparse(Lb[sl(0, 1)])))
                        hi_face = _sparse(Lb[sl(cs[a] - 1, cs[a])])
                        if len(hi_face[0]):
                            st["edge"][(L, i, j, k, a)] = hi_face
        if n_new % 25 == 0:
            for key in [key for key in st["edge"] if key[1] < i - 1]:        # faces nothing will come back to
                del st["edge"][key]
            el = time.time() - t0
            print(f"  {q + 1:,} / {len(todo):,} chunks: read {st['read']:,}, not crossed {st['skipped']:,}, failed "
                  f"{len(st['failed'])}; open faces {len(st['edge']):,}; {el / 60:.0f} min, about "
                  f"{el / n_new * (len(todo) - q - 1) / 60:.0f} min to go", flush=True)
        if n_new % BLOCK == 0:
            save_block()
    if n_new:
        save_block()
    print(f"chunks read {st['read']:,}, not crossed {st['skipped']:,}, failed {len(st['failed'])} {st['failed'][:5]}; "
          + "; ".join(f"level {L:.0f} um: {st['vox'][L] * TR.VOXVOL / THICK:,.0f} um2, background "
                      f"{st['bg'][L] / max(st['vox'][L], 1):.1%}" for L in levels), flush=True)
    return sorted(glob.glob(os.path.join(parts, "block_*.pkl"))), st


def fetch(run="20261206"):
    import caveclient
    from cloudvolume import CloudVolume
    from faab import synsnap
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    p = os.path.join(d, "shell.pkl")
    tag = json.load(open(os.path.join(d, "meta.json")))["tag"]
    when = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None).tags().set_index("tag").loc[tag].timestamp.to_pydatetime()
    client = caveclient.CAVEclient(DATASTACK)
    t_all = time.time()
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {
        "levels": {}, "sv2root": {}, "tag": tag, "when": when, "failed": [], "area": {}, "background": {}}
    missing = tuple(L for L in LEVELS if L not in cache["levels"])
    if not missing:
        print(f"shells already read ({p}); naming only", flush=True)
    else:
        vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                          fill_missing=True, bounded=False, mip=1)
        res = np.array(vol.resolution, float)
        off, cs = np.array(vol.meta.voxel_offset(1), int), np.array(vol.meta.chunk_size(1), int)
        print(f"shells {missing} um below the outer face, {THICK:.0f} um thick (held already: "
              f"{sorted(cache['levels'])}); roots asked at checkpoint {tag} ({when:%Y-%m-%d %H:%M} UTC)", flush=True)
        # the first read keeps its blocks in shell_parts/; levels added later get a folder of their own
        name = "shell_parts" if not cache["levels"] else "shell_parts_" + "_".join(f"{L:.0f}" for L in missing)
        blocks, st = read_shells(d, vol, res, off, cs, levels=missing, parts_name=name)
        cache["failed"] = list(cache.get("failed", [])) + list(st["failed"])
        for L in missing:
            cache["area"][L] = st["vox"][L] * TR.VOXVOL / THICK
            cache["background"][L] = st["bg"][L] / max(st["vox"][L], 1)
            sv, stat, prs = [], [], []
            for b in blocks:
                one = pickle.load(open(b, "rb"))[L]
                sv.append(one["sv"])
                stat.append(one["stat"])
                prs.append(one["pairs"])
            S = pd.DataFrame(np.vstack(stat)).assign(sv=np.concatenate(sv)).groupby("sv").sum()
            keep = S[0].to_numpy() >= MIN_SV
            svk = S.index.to_numpy(np.int64)[keep]
            P = pd.DataFrame(np.vstack(prs), columns=["a", "b", "n"]).groupby(["a", "b"]).n.sum().reset_index().to_numpy(np.int64)
            P = P[np.isin(P[:, 0], svk) & np.isin(P[:, 1], svk)]
            cache["levels"][L] = dict(sv=svk, stat=S.to_numpy(float)[keep], pairs=P)
            print(f"  level {L:.0f} um: {len(S):,} supervoxels, {len(svk):,} of >= {MIN_SV} voxels, {len(P):,} touching "
                  f"pairs among those", flush=True)
        cache["old_used"] = False
        pickle.dump(cache, open(p, "wb"))
    sv2root = cache["sv2root"]
    allsv = np.unique(np.concatenate([cache["levels"][L]["sv"] for L in LEVELS]))
    old = os.path.join(d, "cartridges.pkl")
    if os.path.exists(old) and not cache.get("old_used"):
        oc = pickle.load(open(old, "rb"))
        if oc.get("tag") == tag:
            got = 0
            for v in allsv.tolist():
                r = oc["sv2root"].get(v)
                if r is not None and v not in sv2root:
                    sv2root[v] = r
                    got += 1
            print(f"names taken from cartridges.pkl (same checkpoint): {got:,}", flush=True)
        del oc
        cache["old_used"] = True
        pickle.dump(cache, open(p, "wb"))
    need = [v for v in allsv.tolist() if v not in sv2root]
    print(f"supervoxels to name: {len(need):,} of {len(allsv):,} ({-(-len(need) // 50000)} get_roots calls, "
          f"{CAVE_GAP:.0f} s apart)", flush=True)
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
                    sys.exit("CAVE did not answer twice: stopped (shells and names so far are kept; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
        if (i // 50000) % 5 == 4:
            pickle.dump(cache, open(p, "wb"))
        print(f"  named {min(i + 50000, len(need)):,} / {len(need):,}", flush=True)
    pickle.dump(cache, open(p, "wb"))
    print(f"kept {p} ({(time.time() - t_all) / 60:.0f} min)")


def trunk(P):
    return P[(P.span >= TR.TRUNK["span"]) & (P.area_um2 >= TR.TRUNK["area"])]


def profiles(run="20261206"):
    """-> shell_profiles.parquet: level, root, vox, area_um2, x, y, z (um), major, minor (in-plane standard
    deviations, um), span (as trunks.profiles), nx, ny, nz (the shell normal there, pointing deeper), piece, pieces,
    label (cells.tsv), group (clusters.tsv)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    d = run_dir(run)
    cache = pickle.load(open(os.path.join(d, "shell.pkl"), "rb"))
    dep = Depth(quiet=True)
    s2r = cache["sv2root"]
    out = []
    for L in LEVELS:
        sl = cache["levels"][L]
        sv, st = sl["sv"], sl["stat"]
        rt = np.array([s2r.get(int(v), 0) for v in sv], dtype=np.int64)
        ok = rt != 0
        sv, st, rt = sv[ok], st[ok], rt[ok]
        idx = pd.Series(np.arange(len(sv)), index=sv)
        pr = sl["pairs"]
        ia, ib = idx.reindex(pr[:, 0]).to_numpy(), idx.reindex(pr[:, 1]).to_numpy()
        m = ~np.isnan(ia) & ~np.isnan(ib)
        ia, ib = ia[m].astype(int), ib[m].astype(int)
        same = rt[ia] == rt[ib]
        G = coo_matrix((np.ones(same.sum()), (ia[same], ib[same])), shape=(len(sv), len(sv)))
        _, comp = connected_components(G, directed=False)
        S = pd.DataFrame(st).assign(comp=comp).groupby("comp").sum()
        root = pd.Series(rt).groupby(comp).first().to_numpy()
        a = S.to_numpy(float)
        n = a[:, 0]
        c = a[:, 1:4] / n[:, None]
        C = np.zeros((len(n), 3, 3))
        for (i, j), col in zip(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)), range(4, 10)):
            C[:, i, j] = C[:, j, i] = a[:, col] / n - c[:, i] * c[:, j]
        xyz = c + dep.o
        N = dep.normal(xyz)
        Pj = np.eye(3)[None] - N[:, :, None] * N[:, None, :]
        w = np.linalg.eigvalsh(Pj @ C @ Pj)
        h = a[:, 10] / n
        span = np.sqrt(np.maximum(a[:, 11] / n - h ** 2, 0)) / (THICK / np.sqrt(12))
        P = pd.DataFrame(dict(level=L, root=root, vox=n.astype(int), area_um2=n * TR.VOXVOL / THICK, x=xyz[:, 0],
                              y=xyz[:, 1], z=xyz[:, 2], major=np.sqrt(np.maximum(w[:, 2], 0)),
                              minor=np.sqrt(np.maximum(w[:, 1], 0)), span=span, nx=N[:, 0], ny=N[:, 1], nz=N[:, 2]))
        P = P.sort_values(["root", "vox"], ascending=[True, False])
        P["piece"] = P.groupby("root").cumcount()
        P["pieces"] = P.groupby("root").root.transform("size")
        out.append(P)
    P = pd.concat(out, ignore_index=True)
    Cl = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    rs = P.root.astype(str)
    P["label"] = rs.map(Cl.set_index("id").label).fillna("")
    P["group"] = rs.map(K.set_index("cell").cluster.replace({"c01": "Mi1-like", "c09": "Mi1-like"})).fillna("")
    P.to_parquet(os.path.join(d, "shell_profiles.parquet"), index=False)
    t = trunk(P)
    print(f"{len(P):,} profiles of {P.root.nunique():,} roots on {len(LEVELS)} shells; trunk-like {len(t):,}")
    for L, g in t.groupby("level"):
        print(f"  {L:.0f} um below the face (shell {cache['area'][L]:,.0f} um2, background {cache['background'][L]:.1%}): "
              f"trunk-like {len(g):,} ({g.root.nunique():,} roots); typed lamina {g.label.isin(CT.LAM).sum():,} "
              f"({g[g.label.isin(CT.LAM)].root.nunique():,} roots); shape groups {(g.group != '').sum():,}")


def links(a, b, full=False):
    """links between the trunk-like profiles a (one level) and b (the next): same root, within REACH um, each with
    its misfit from the local step field. The field = at each place the median step of the 30 nearest links of roots
    that have exactly one candidate link, refit while dropping links that do not fit. Then one-to-one: per root the
    best-fitting links first. Returns DataFrame(ia, ib, misfit) of the links kept (misfit <= LINK)."""
    A, B = a[["x", "y", "z"]].to_numpy(float), b[["x", "y", "z"]].to_numpy(float)
    ra, rb = a.root.to_numpy(), b.root.to_numpy()
    na, nb = pd.Series(ra).value_counts(), pd.Series(rb).value_counts()
    both = na.index.intersection(nb.index)
    small = both[(na[both] * nb[both]).to_numpy() <= 2500]
    ja = pd.DataFrame(dict(root=ra, ia=np.arange(len(ra))))
    jb = pd.DataFrame(dict(root=rb, ib=np.arange(len(rb))))
    mg = ja[ja.root.isin(small)].merge(jb[jb.root.isin(small)], on="root")
    ia, ib = [mg.ia.to_numpy()], [mg.ib.to_numpy()]
    for r in both.difference(small):                   # roots with very many profiles (glia, large merged segments)
        wa, wb = np.flatnonzero(ra == r), np.flatnonzero(rb == r)
        near = cKDTree(B[wb]).query_ball_point(A[wa], REACH)
        ia.append(np.repeat(wa, [len(x) for x in near]))
        ib.append(wb[np.concatenate([np.asarray(x, int) for x in near])] if sum(map(len, near)) else np.zeros(0, int))
    ia, ib = np.concatenate(ia).astype(int), np.concatenate(ib).astype(int)
    m = np.linalg.norm(B[ib] - A[ia], axis=1) <= REACH
    ia, ib = ia[m], ib[m]
    dv = B[ib] - A[ia]
    per = pd.Series(ra[ia]).map(pd.Series(ra[ia]).value_counts()).to_numpy()
    use = per == 1
    gap = float(b.level.iloc[0] - a.level.iloc[0])
    pred = gap * a[["nx", "ny", "nz"]].to_numpy(float)[ia]          # start: straight down the shell normal
    for thr in (4.0, 3.0, 2.0, 1.5, 1.5):
        w = use & (np.linalg.norm(dv - pred, axis=1) <= thr)
        if w.sum() < 5:
            break
        _, j = cKDTree(A[ia[w]]).query(A[ia], k=min(30, int(w.sum())))
        pred = np.median(dv[w][j], axis=1)
    mis = np.linalg.norm(dv - pred, axis=1)
    Lk = pd.DataFrame(dict(ia=ia, ib=ib, misfit=mis, root=ra[ia])).sort_values("misfit")
    if full:                                           # every candidate link, for a look
        return Lk.assign(step=np.linalg.norm(dv, axis=1)[Lk.index]), pred
    Lk = Lk[Lk.misfit <= LINK]
    Lk = Lk.drop_duplicates("ia").drop_duplicates("ib")
    return Lk[["ia", "ib", "misfit"]], float(np.median(np.linalg.norm(pred, axis=1)))


def fibers(run="20261206", ref=REF):
    """-> shell_fibers.parquet: one row per fiber = a trunk-like profile at the reference level `ref`, with the same
    root's trunk-like profiles at the other levels where a link fits the local step field (misfit <= LINK um; chains
    1 -> 4 -> 7 -> 10). Columns: root, label, group, kind, x, y, z (at ref), levels (how many levels the chain holds, 1 =
    seen at ref only), misfit (largest of its links), area2 (mean cross-section), x4.. / x7.. / x10.. (its place at each
    level), dx, dy, dz (unit direction, deeper; the shell normal for a fiber seen at one level), slant_deg, the site
    counts and flow. Two profiles of one root within DEDUP um at ref are one fiber (pieces of a terminal arbor): the
    one followed over more levels, then the larger, is kept.
    ref = 4 um (2026-12-23): the L1 / L2 axons END between 4 and 10 um (typed L1 with a trunk-like profile at 4 / 7 /
    10 um: 102 / 55 / 12 of 116; L2 108 / 98 / 69 of 112), so at 7 um with a link required only 60% of the typed
    lamina cells were a fiber."""
    d = run_dir(run)
    P = pd.read_parquet(os.path.join(d, "shell_profiles.parquet"))
    t = trunk(P)
    ref = float(ref)
    lv = sorted(LEVELS)
    T = [t[t.level == L].reset_index(drop=True) for L in lv]
    LK = [links(T[j], T[j + 1]) for j in range(len(lv) - 1)]
    print("trunk-like profiles at " + " / ".join(f"{L:.0f}" for L in lv) + " um: " + " / ".join(f"{len(x):,}" for x in T)
          + f"; links that fit the local step (<= {LINK} um): " + ", ".join(
              f"{lv[j]:.0f}-{lv[j + 1]:.0f} um {len(lk):,} (step {st_:.1f} um)" for j, (lk, st_) in enumerate(LK)))
    ch = None
    for j, (lk, _) in enumerate(LK):
        one = lk.rename(columns={"ia": f"i{j}", "ib": f"i{j + 1}", "misfit": f"m{j}"})
        ch = one if ch is None else ch.merge(one, on=f"i{j}", how="outer")
    k = lv.index(float(ref))
    col = f"i{k}"
    ch = ch[ch[col].notna()]
    alone = np.setdiff1d(np.arange(len(T[k])), ch[col].to_numpy(int))
    ch = pd.concat([ch, pd.DataFrame({col: alone})], ignore_index=True)
    X = ["x", "y", "z"]
    F = T[k].loc[ch[col].to_numpy(int), ["root", "label", "group", "x", "y", "z", "nx", "ny", "nz"]].reset_index(drop=True)
    areas = []
    for j, L in enumerate(lv):
        idx = ch[f"i{j}"].to_numpy(float)
        ok = ~np.isnan(idx)
        pos = np.full((len(ch), 3), np.nan)
        ar = np.full(len(ch), np.nan)
        pos[ok] = T[j].loc[idx[ok].astype(int), X].to_numpy(float)
        ar[ok] = T[j].loc[idx[ok].astype(int), "area_um2"].to_numpy(float)
        F[[f"x{L:.0f}", f"y{L:.0f}", f"z{L:.0f}"]] = pos
        areas.append(ar)
    A = np.array(areas)
    F["levels"] = (~np.isnan(A)).sum(0)
    F["area2"] = np.nanmean(A, axis=0)
    F["area_ref"] = A[k]
    F["misfit"] = ch[[f"m{j}" for j in range(len(lv) - 1)]].max(axis=1).to_numpy()
    F["ref"] = ref
    first = np.full((len(F), 3), np.nan)
    last = np.full((len(F), 3), np.nan)
    for L in lv:
        p = F[[f"x{L:.0f}", f"y{L:.0f}", f"z{L:.0f}"]].to_numpy(float)
        ok = ~np.isnan(p[:, 0])
        first[ok & np.isnan(first[:, 0])] = p[ok & np.isnan(first[:, 0])]
        last[ok] = p[ok]
    dv = last - first
    n = np.linalg.norm(dv, axis=1)
    N = F[["nx", "ny", "nz"]].to_numpy(float)
    dv = np.where((n > 0)[:, None], dv / np.maximum(n, 1e-9)[:, None], N)
    F["dx"], F["dy"], F["dz"] = dv[:, 0], dv[:, 1], dv[:, 2]
    F["slant_deg"] = np.where(n > 0, np.degrees(np.arccos(np.clip((dv * N).sum(1), -1, 1))), np.nan)
    n_all = len(F)
    F = F.sort_values(["levels", "area_ref"], ascending=False).reset_index(drop=True)
    keep = np.ones(len(F), bool)
    for _, g in F.groupby("root"):
        if len(g) < 2:
            continue
        Q = g[X].to_numpy(float)
        for a_, b_ in sorted(cKDTree(Q).query_pairs(DEDUP)):
            if keep[g.index[a_]]:
                keep[g.index[b_]] = False
    F = F[keep].reset_index(drop=True)
    F["kind"] = np.where(F.label.isin(CT.LAM), "lamina", np.where(F.group != "", "medulla group", "unlabeled"))
    tag = json.load(open(os.path.join(d, "meta.json")))["tag"]
    Ns = CT.root_sites(d, F.root.astype(np.int64).unique(), tag)
    for c in CT.SITES:
        F[c] = F.root.map(Ns[c]).fillna(0).astype(int)
    F["n_LA"], F["n_ME"], F["n_all"] = F.out_LA + F.in_LA, F.out_ME + F.in_ME, F.out_all + F.in_all
    F["flow"] = np.where(F.n_LA < 5, "", np.where(F.out_all < 20, "fragment", np.where(
        F.out_LA >= 0.5 * F.out_all, "centrifugal", "feedforward")))
    F.attrs = {}
    F.to_parquet(os.path.join(d, "shell_fibers.parquet"), index=False)
    per = F.groupby("root").size()
    print(f"fibers at {ref:.0f} um: {len(F):,} of {F.root.nunique():,} roots ({n_all - len(F):,} second pieces within "
          f"{DEDUP} um dropped); levels seen {F.levels.value_counts().sort_index().to_dict()}; slant against the shell "
          f"normal median {F.slant_deg.median():.0f} deg (10-90% {F.slant_deg.quantile(.1):.0f}-{F.slant_deg.quantile(.9):.0f}); "
          f"roots with 2 / 3+ fibers {(per == 2).sum():,} / {(per >= 3).sum():,}")
    r = F[F.n_LA >= 5]
    r1 = r.drop_duplicates("root")
    print(f"reaching the lamina (>= 5 sites in LA_R): {len(r):,} fibers of {r.root.nunique():,} roots; flow "
          f"{r1.flow.value_counts().to_dict()}")
    print(pd.crosstab(r1.label.where(r1.label.isin(CT.LAM), r1.kind), r1.flow).to_string())
    Cl = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    lam = Cl[Cl.label.isin(CT.LAM)]
    have = set(F.root.astype(str))
    print(f"typed lamina cells of the run: {len(lam):,}; a fiber {int(lam.id.isin(have).sum()):,} "
          f"({lam.id.isin(have).mean():.2f}); by type " + ", ".join(
              f"{k_} {int(lam.id[lam.label == k_].isin(have).sum())}/{int((lam.label == k_).sum())}" for k_ in CT.LAM))


def select(F, need=0, max_misfit=None):
    """the fibers the columns are built from: feed-forward and lamina-reaching, and
      need = 0 (default)  the INCOMING AXONS: profiles at the reference level that are followed UP to the shallowest
                          shell (1 um, above the terminals); for a root with none, its main profile (the one
                          followed over the most levels, then the largest). If the reference level is the shallowest:
                          the main profile + the root's others that run deeper.
      need = 1 / 2 / 3    every profile seen at >= that many levels
    Why: at 4 um a lamina cell has more trunk-like profiles than its axon: branches of its terminal arbor, often
    in the neighbouring columns (typed L1: 1.3 further profiles > 6 um from the main one per cell, L3-L5 0.4).
    Taking them all puts one cell in several columns (472 roots) and blurs the columns; the 1 um shell tells the
    axon that comes in from a branch (roots in several columns 42). Scored 2026-12-23, tmp/shell_variants4.py:
    reference 1 um itself finds more typed cells (672 / 739) but joins neighbouring columns there (a repeated type
    in 29% of typed columns against 16%)."""
    F = F.sort_values(["levels", "area_ref"], ascending=False)
    main = ~F.duplicated("root")
    top = f"x{min(LEVELS):.0f}"
    if need == 0 and top in F and float(F.ref.iloc[0]) != min(LEVELS):
        up = F[top].notna()
        has_up = F.root.map(F[up].groupby("root").size()).fillna(0) > 0
        pick = up | (main & ~has_up)
    elif need == 0:
        pick = main | (F.levels >= 2)
    else:
        pick = F.levels >= need
    m = (F.n_LA >= 5) & (F.flow == "feedforward") & pick
    if max_misfit is not None:
        m &= F.misfit.isna() | (F.misfit <= max_misfit)
    return F[m].sort_index().reset_index().rename(columns={"index": "fi"})


def cluster(Q, min_n=1, spacing=6.0):
    """(column label per fiber, 0 = none; the cut; dip / peak beyond it; the smoothed pair-density curve)"""
    from scipy.ndimage import gaussian_filter1d
    pr = cKDTree(Q).query_pairs(12.0, output_type="ndarray")
    dd = np.linalg.norm(Q[pr[:, 0]] - Q[pr[:, 1]], axis=1)
    h, ed = np.histogram(dd, bins=np.arange(0, 12.01, 0.25))
    ctr = 0.5 * (ed[1:] + ed[:-1])
    hs = gaussian_filter1d(h / np.maximum(ctr, 0.1), 1.5)
    w = (ctr > 1.0) & (ctr < 5.0)
    cut = float(ctr[w][np.argmin(hs[w])])
    return CT.accept(Q, cut, int(min_n), 0.7 * float(spacing)), cut, float(hs[w].min() / hs[ctr > cut].max()), (ctr, hs)


def columns(run="20261206", need=0, max_misfit=None, min_n=1, spacing=6.0):
    from scipy.cluster.hierarchy import fcluster, linkage
    d = run_dir(run)
    need = int(need)
    max_misfit = None if max_misfit in (None, "None", "") else float(max_misfit)
    F = pd.read_parquet(os.path.join(d, "shell_fibers.parquet"))
    ref = float(F.ref.iloc[0]) if "ref" in F else REF
    X = ["x", "y", "z"]
    G = select(F, need, max_misfit)
    Q = G[X].to_numpy(float)
    how = "incoming axons: followed up to the shallowest shell, else a root's main profile" if need == 0 else f"seen at >= {need} levels"
    print(f"feed-forward lamina-reaching fibers ({how}): {len(G):,} of "
          f"{G.root.nunique():,} roots ({G.kind.value_counts().to_dict()}; levels {G.levels.value_counts().sort_index().to_dict()})")
    lab, cut, dip, (ctr, hs) = cluster(Q, min_n, spacing)
    print("   pair density per ring area by distance (relative): " + " ".join(
        f"{c:.1f}:{v / hs.max():.2f}" for c, v in zip(ctr[1::2], hs[1::2])))
    print(f"   cut at the dip: {cut:.2f} um (dip / peak beyond it: {dip:.2f})")
    G["column"] = lab
    M = G[G.column > 0].copy()
    M["column"] = M.column.map({v: k + 1 for k, v in enumerate(sorted(M.column.unique()))})
    B = M.groupby("column").agg(n=("root", "size"), x=("x", "mean"), y=("y", "mean"), z=("z", "mean"),
                                dx=("dx", "mean"), dy=("dy", "mean"), dz=("dz", "mean"),
                                lamina=("kind", lambda s: int((s == "lamina").sum())))
    cen = B[X].reindex(M.column).to_numpy(float)
    M["r"] = np.linalg.norm(M[X].to_numpy(float) - cen, axis=1)
    B["radius"] = M.groupby("column").r.median()
    B["types"] = M[M.kind == "lamina"].groupby("column").label.apply(lambda s: ",".join(sorted(s)))
    B["types"] = B.types.fillna("")
    B["roots"] = M.groupby("column").root.nunique()
    M["several"] = M.groupby("root").column.transform("nunique") >= 2
    B = B.reset_index()
    BX = B[X].to_numpy(float)
    nn = cKDTree(BX).query(BX, k=2)[0][:, 1]
    B["nearest_um"] = nn
    B["ref"] = ref
    B.to_csv(os.path.join(d, "shell_columns.tsv"), sep="\t", index=False)
    M[["column", "root", "label", "kind", "group", "levels", "x", "y", "z", "area2", "several"]].to_csv(
        os.path.join(d, "shell_column_members.tsv"), sep="\t", index=False)
    print(f"COLUMNS: {len(B):,} (by fibers 1 / 2 / 3+: {(B.n == 1).sum()} / {(B.n == 2).sum()} / {(B.n >= 3).sum()}; "
          f"median {B.n.median():.0f}, most {B.n.max()}); a fiber {B.radius[B.n >= 3].median():.2f} um from its column's "
          f"centre; nearest column median {np.median(nn):.2f} um (10-90% {np.percentile(nn, 10):.1f}-"
          f"{np.percentile(nn, 90):.1f}; closer than 3 um {(nn < 3).sum()})")
    rng = np.random.default_rng(0)
    sub = Q[rng.choice(len(Q), len(B), replace=False)]
    nr = cKDTree(sub).query(sub, k=2)[0][:, 1]
    print(f"   regularity of the centres (mean / sd of the nearest distance): {nn.mean() / nn.std():.2f}; the same number "
          f"of single fibers drawn at random: {nr.mean() / nr.std():.2f}")
    print("CHECKS with labels (not used to find the columns):")
    F["in_column"] = F.index.isin(M.fi)
    for k, g in F[(F.n_LA >= 5) | (F.kind != "unlabeled")].groupby("kind"):
        print(f"   {k:14s}: fibers in a column {g.in_column.mean():.2f} of {len(g):,}")
    Cl = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
    lam = Cl[Cl.label.isin(["L1", "L2", "L3", "L4", "L5"])]
    inc = set(M.root.astype(str))
    print(f"   typed L1-L5 cells of the run in a column: {int(lam.id.isin(inc).sum())} of {len(lam)} "
          f"({lam.id.isin(inc).mean():.2f}); " + ", ".join(
              f"{k} {int(lam.id[lam.label == k].isin(inc).sum())}/{int((lam.label == k).sum())}" for k in sorted(lam.label.unique())))
    tb = B[B.lamina >= 1].types.str.split(",")
    dup = tb.map(lambda L: max(pd.Series(L).value_counts()))
    print(f"   columns with typed lamina axons: {len(tb)}; with a repeated type (two L2 etc.): {(dup >= 2).sum()} "
          f"({(dup >= 2).mean():.2f}); typed axons per such column median {tb.map(len).median():.0f}")
    Lm = F[F.kind == "lamina"]
    lab2 = fcluster(linkage(Lm[X].to_numpy(float), "average"), cut, "distance")
    Cc = Lm.assign(b=lab2).groupby("b").filter(lambda s: len(s) >= 2).groupby("b")[X].mean().to_numpy()
    dmin = cKDTree(BX).query(Cc)[0]
    print(f"   typed-only bundles (>= 2 typed axons): {len(Cc)}; with a label-free column within 1.5 um: "
          f"{(dmin <= 1.5).sum()} ({(dmin <= 1.5).mean():.2f})")
    # do the columns hold together at the other levels? (label-free)
    for L in sorted(LEVELS):
        cols = [f"x{L:.0f}", f"y{L:.0f}", f"z{L:.0f}"]
        m = G[(G.column > 0) & G[cols[0]].notna()]
        if L == ref or len(m) < 50:
            continue
        Qm = m[cols].to_numpy(float)
        prs = cKDTree(m[X].to_numpy(float)).query_pairs(9.0, output_type="ndarray")
        same = m.column.to_numpy()[prs[:, 0]] == m.column.to_numpy()[prs[:, 1]]
        dl = np.linalg.norm(Qm[prs[:, 0]] - Qm[prs[:, 1]], axis=1)
        print(f"   at {L:.0f} um: fibers of one column lie a median {np.median(dl[same]):.2f} um apart (within the cut "
              f"{(dl[same] <= cut).mean():.2f}); fibers of neighbouring columns {np.median(dl[~same]):.2f} um (within "
              f"the cut {(dl[~same] <= cut).mean():.2f})")
    Ms = M[M.several]
    sv = Ms.groupby("root").agg(n_columns=("column", "nunique"), label=("label", "first"), kind=("kind", "first"))
    sv["apart_um"] = [round(float(max(np.linalg.norm(p - q) for p in g[X].to_numpy(float) for q in g[X].to_numpy(float))), 1)
                      for _, g in Ms.groupby("root")]
    sv = sv.sort_values(["n_columns", "apart_um"], ascending=False)
    sv.to_csv(os.path.join(d, "shell_several.tsv"), sep="\t")
    print(f"roots that are a fiber of two or more columns: {len(sv)} (typed {int(sv.label.isin(CT.LAM).sum())}); in 2 / 3 "
          f"/ 4+ columns {(sv.n_columns == 2).sum()} / {(sv.n_columns == 3).sum()} / {(sv.n_columns >= 4).sum()}; apart "
          f"< 8 um {(sv.apart_um < 8).sum()}, 8-20 um {((sv.apart_um >= 8) & (sv.apart_um < 20)).sum()}, >= 20 um "
          f"{(sv.apart_um >= 20).sum()} -> shell_several.tsv")
    wiring(d, B, M, ref)


def wiring(d, B, M, ref=REF):
    """the run's medulla cells (shape groups) by the columns: synapses from the columns' member fibers (roots in
    several columns left out), the top column and its share; and the column nearest to the cell's own trunk at the
    middle level (3D distance on one shell). -> shell_wiring.tsv"""
    X = ["x", "y", "z"]
    K = pd.read_csv(os.path.join(d, "clusters.tsv"), sep="\t", dtype={"cell": str})
    grp = K.set_index("cell").cluster.replace({"c01": "Mi1-like", "c09": "Mi1-like"})
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["pre", "post"])
    S = S.assign(pre=S.pre.astype(np.int64), post=S.post.astype(str))
    one = M[~M.several].drop_duplicates("root").set_index("root")
    S = S[S.pre.isin(one.index) & S.post.isin(grp.index)]
    S = S.assign(column=S.pre.map(one.column).to_numpy(), labeled=S.pre.map(one.label).isin(CT.LAM).to_numpy())
    print(f"WIRING: synapses from column members onto the shape-group cells: {len(S):,} ({S.labeled.mean():.0%} from "
          f"typed members)")
    W = S.groupby(["post", "column"]).size().rename("syn").reset_index()
    tot = W.groupby("post").syn.sum()
    top = W.sort_values("syn", ascending=False).drop_duplicates("post").set_index("post")
    ncol = W.groupby("post").size()
    P = pd.read_parquet(os.path.join(d, "shell_profiles.parquet"))
    t = trunk(P)
    t = t[(t.group != "") & (t.level == ref)].sort_values("area_um2", ascending=False).drop_duplicates("root")
    tpos = t.assign(root=t.root.astype(str)).set_index("root")[X]
    tree, cols = cKDTree(B[X].to_numpy(float)), B.column.to_numpy()
    rows = []
    for cell, n in tot.items():
        if n < 5:
            continue
        r = dict(cell=cell, group=grp[cell], syn=int(n), top_column=int(top.column[cell]),
                 share_top=float(top.syn[cell] / n), n_columns=int(ncol[cell]))
        if cell in tpos.index:
            dd_, j = tree.query(tpos.loc[cell].to_numpy(float), k=3)
            near = cols[j].tolist()
            r.update(trunk_nearest=int(near[0]), to_nearest_um=float(dd_[0]),
                     top_is_nearest=bool(near[0] == r["top_column"]), top_in_3=bool(r["top_column"] in near))
        rows.append(r)
    Wc = pd.DataFrame(rows)
    Wc.to_csv(os.path.join(d, "shell_wiring.tsv"), sep="\t", index=False)
    rng = np.random.default_rng(0)
    print(f"cells with >= 5 synapses from column members: {len(Wc):,}; with a trunk at {ref:.0f} um "
          f"{int(Wc.to_nearest_um.notna().sum()):,}")
    print("group      cells  syn  share from the top column  columns giving | with a trunk: top = nearest to the "
          "trunk (chance), top among the 3 nearest")
    for g, s in list(Wc.groupby("group")) + [("all", Wc)]:
        if len(s) < 15:
            continue
        v = s.dropna(subset=["to_nearest_um"])
        v = v[v.to_nearest_um <= 6.0]
        ch = np.mean([(rng.permutation(v.top_column.to_numpy()) == v.trunk_nearest.to_numpy()).mean()
                      for _ in range(500)]) if len(v) else np.nan
        print(f"{g:9s} {len(s):5d} {s.syn.median():4.0f}  {s.share_top.median():.2f}  {s.n_columns.median():.0f} | "
              f"{len(v):4d}: {v.top_is_nearest.mean():.2f} ({ch:.2f}), {v.top_in_3.mean():.2f}")


def link(run="20261206", n_columns=12, at=None, gap=15.0):
    """Spelunker link (README scene, faab.nglink): EVERY column centre as a short white line along its fibers, and
    the fibers of the n_columns columns of >= 3 fibers nearest `at` ('x,y,z' um; default the middle of the map), each
    column one color (Okabe-Ito, cycling). One read-only is_latest_roots call, then one get_latest_roots per outdated
    root, `gap` s apart. Writes TMP/<stamp>_shell_columns_ng.txt"""
    import datetime as dt
    import caveclient
    from faab import nglink
    from faab.clients.cave import DATASTACK, throttle
    from faab.config import TMP
    VIEW = np.array([16.0, 16.0, 45.0])
    X = ["x", "y", "z"]
    d = run_dir(run)
    B = pd.read_csv(os.path.join(d, "shell_columns.tsv"), sep="\t")
    M = pd.read_csv(os.path.join(d, "shell_column_members.tsv"), sep="\t")
    ref = float(B.ref.iloc[0]) if "ref" in B else REF
    if at:
        c0 = np.array([float(v) for v in at.split(",")])
    else:                                    # where the typed lamina axons are: a column with >= 4 typed types
        rich = B[B.types.fillna("").map(lambda s: len(set(s.split(",")) - {""})) >= 4][X].to_numpy(float)
        c0 = rich[np.argmin(np.linalg.norm(rich - np.median(rich, axis=0), axis=1))]
    big = B[B.n >= 3].copy()
    big["r"] = np.linalg.norm(big[X].to_numpy(float) - c0, axis=1)
    b = big.sort_values("r").head(int(n_columns))
    m = M[M.column.isin(b.column)]
    ids = np.array(sorted(set(m.root.astype(np.int64))), dtype=np.int64)
    client = caveclient.CAVEclient(DATASTACK)
    t = throttle(time.time() - 60, gap)
    latest = np.asarray(client.chunkedgraph.is_latest_roots(ids)).astype(bool)
    now = dict(zip(ids.tolist(), ids.tolist()))
    print(f"{len(b)} columns nearest {c0.round(0).tolist()}, {len(ids)} fibers; roots still current {int(latest.sum())}",
          flush=True)
    for r in ids[~latest].tolist():
        t = throttle(t, gap)
        new = np.asarray(client.chunkedgraph.get_latest_roots(r)).astype(np.int64).tolist()
        now[r] = new[0] if len(new) == 1 else -1
    neurons = []
    for i, (_, bb) in enumerate(b.iterrows()):
        s = m[m.column == bb.column]
        cur = list(dict.fromkeys(str(now[int(r)]) for r in s.root if now[int(r)] > 0))
        typed = sorted(x for x in s.label.fillna("") if x)
        what = (", ".join(typed) + (f" + {len(s) - len(typed)} untyped" if len(s) > len(typed) else "")) if typed \
            else f"{len(s)} untyped"
        neurons.append({"name": f"column {i + 1}: {len(s)} fibers ({what})", "color": CT.OKABE[i % 7], "ids": cur})
    lines = []
    for _, bb in B.iterrows():
        c, a = bb[X].to_numpy(float), bb[["dx", "dy", "dz"]].to_numpy(float)
        a = a / np.linalg.norm(a)
        p0, p1 = np.round((c - 3 * a) * 1000 / VIEW).astype(int), np.round((c + 3 * a) * 1000 / VIEW).astype(int)
        lines.append([[int(v) for v in p0], [int(v) for v in p1]])
    home = np.round(b[X].to_numpy(float).mean(0) * 1000 / VIEW).astype(int)
    spec = {"neurons": neurons,
            "annotations": [{"name": f"all {len(B)} column centers (6 um along the fibers, {ref:.0f} um below the medulla face)",
                             "color": "#FFFFFF", "lines": lines}],
            "meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"]}], "layout": "xy-3d", "image": True,
            "position": [int(v) for v in home], "scale": 9000, "compact": True, "select": neurons[0]["name"]}
    url = nglink.to_url(nglink.build(spec))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dd%H%M%StUTC")
    out = os.path.join(TMP, f"{stamp}_shell_columns_ng.txt")
    open(out, "w").write(url + "\n")
    print(f"   {sum(len(n['ids']) for n in neurons)} fibers in {len(neurons)} layers, {len(lines)} lines; {len(url):,} "
          f"characters -> {out}")
    for n in neurons:
        print("   " + n["name"])


if __name__ == "__main__":
    {"fetch": fetch, "profiles": profiles, "fibers": fibers, "columns": columns, "link": link}[sys.argv[1]](*sys.argv[2:])
